
import numpy
import random
import os
import tempfile
import shutil
import subprocess
import glob
import sys

from aletheialib import utils

from scipy.io import savemat, loadmat
from scipy import signal # ndimage
from imageio import imread
from PIL import Image

from multiprocessing.dummy import Pool as ThreadPool
from multiprocessing import cpu_count



# {{{ Ensemble4Stego

#M_BIN="/usr/local/MATLAB/R2013a/bin/matlab -nodesktop -nojvm -nosplash -r"
_q = utils.octave_str # quote strings for Octave code

class Ensemble4Stego:

    def fit(self, X, y):

        import hdf5storage

        currdir=os.path.dirname(__file__)
        basedir=os.path.abspath(os.path.join(currdir, os.pardir))        
        m_path=os.path.join(basedir, 'aletheia-cache', 'octave')

        self.__tmpdir=tempfile.mkdtemp()

        y=numpy.array(y)
        n_features = X.shape[1]
        Xc=X[y==0]
        Xs=X[y==1]

        # Use the same number of cover and stego samples
        n = min(len(Xc), len(Xs))
        Xc=Xc[:n]
        Xs=Xs[:n]

        pcover=self.__tmpdir+"/F_train_cover.mat"
        #savemat(pcover, mdict={'F': numpy.array(Xc)}, oned_as='column')
        hdf5storage.savemat(pcover, {'F': numpy.array(Xc)})

        pstego=self.__tmpdir+"/F_train_stego.mat"
        #savemat(pstego, mdict={'F': numpy.array(Xs)}, oned_as='column')
        hdf5storage.savemat(pstego, {'F': numpy.array(Xs)})

        pclf=self.__tmpdir+"/clf.mat"

        del Xc
        del Xs
        del X

        m_code=""
        m_code+="cd("+_q(self.__tmpdir)+");"
        m_code+="addpath("+_q(m_path)+");"
        m_code+="warning('off');"
        m_code+="ensemble_fit("+_q(pcover)+", "+_q(pstego)+", "+_q(pclf)+");"
        m_code+="exit"
        p=utils.run_octave(m_code)

        self.__mat_clf=loadmat(pclf)
        self.__mat_clf["n_features"] = numpy.array([[n_features]])
        shutil.rmtree(self.__tmpdir)

    def predict_proba(self, X):

        import hdf5storage

        currdir=os.path.dirname(__file__)
        basedir=os.path.abspath(os.path.join(currdir, os.pardir))      
        m_path=os.path.join(basedir, 'aletheia-cache', 'octave')

        self.__tmpdir=tempfile.mkdtemp()

        prob=[]

        path=self.__tmpdir+"/F_test.mat"
        #savemat(path, mdict={'F': numpy.array(X)}, oned_as='column')
        hdf5storage.savemat(path, {'F': numpy.array(X)})

        pclf=self.__tmpdir+"/clf.mat"
        savemat(pclf, self.__mat_clf)

        pvotes=self.__tmpdir+"/votes.txt"

        m_code=""
        m_code+="cd("+_q(self.__tmpdir)+");"
        m_code+="addpath("+_q(m_path)+");"
        m_code+="warning('off');"
        m_code+="ensemble_predict("+_q(pclf)+", "+_q(path)+", "+_q(pvotes)+");"
        m_code+="exit"
        p=utils.run_octave(m_code)

        with open(pvotes, 'r') as f:
            lines=f.readlines()
        f.close()

        shutil.rmtree(self.__tmpdir)

        for l in lines:
            votes=(1+float(l)/500)/2
            prob.append( [1-votes, votes] )

        return prob


    def predict(self, X):
        results=[]
        proba=self.predict_proba(X)
        for p in proba:
            if p[0]>=0.5:
                results.append(0)
            else:
                results.append(1)
        return numpy.array(results)

    def score(self, X, y):
        Z=self.predict(X)
        result=numpy.count_nonzero(Z==y)
        return round(float(result)/len(y), 2)


    def save(self, path):
        savemat(path, self.__mat_clf, appendmat=False)

    def load(self, path):
        self.__mat_clf=loadmat(path, appendmat=False)

    def n_features(self):
        """ Dimension of the features the model was trained with. Older
            models do not store it: the highest feature index used by the
            random subspaces is taken instead (with ~80 learners of 800
            features it is, in practice, the dimension) """
        if "n_features" in self.__mat_clf:
            return int(self.__mat_clf["n_features"].ravel()[0])
        clf = self.__mat_clf["clf"]
        return max(int(clf[i,0]["subspace"][0,0].max())
                   for i in range(clf.shape[0]))

    def features_error(self, X):
        """ Error message if the features do not have the dimension of the
            model, or None. A model trained on grayscale features would
            otherwise use only the first channel of a color image """
        expected = self.n_features()
        n = X.shape[-1]
        exact = "n_features" in self.__mat_clf
        if n < expected or (exact and n != expected) or n > expected*1.01:
            return (f"the features have dimension {n}, but the model expects "
                    f"{expected} (a model trained on grayscale images needs "
                    f"grayscale images, and a color model color images)")
        return None

# }}}

# {{{ Tensorflow NN

import numpy as np
import tensorflow as tf
import efficientnet.tfkeras as efn
import tensorflow.keras.layers as L
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import optimizers
from tensorflow.keras import callbacks


# {{{ AccumulatingModel
import tensorflow as tf

class AccumulatingModel(tf.keras.Model):
    def __init__(self, accum_steps=2, **kwargs):
        super().__init__(**kwargs)
        self.accum_steps = tf.constant(accum_steps, dtype=tf.int64)
        self._accum_step_counter = tf.Variable(0, dtype=tf.int64, trainable=False)
        self._grad_accums = None

    @tf.function
    def train_step(self, data):
        x, y = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss_real = self.compute_loss(x, y, y_pred, training=True)
            loss = loss_real / tf.cast(self.accum_steps, loss_real.dtype)

        grads = tape.gradient(loss, self.trainable_variables)

        if self._grad_accums is None:
            self._grad_accums = [
                tf.Variable(tf.zeros_like(v), trainable=False)
                for v in self.trainable_variables
            ]

        for ga, g in zip(self._grad_accums, grads):
            if g is not None:
                ga.assign_add(g)

        self._accum_step_counter.assign_add(1)

        def _apply():
            grads_and_vars = [(ga, v) for ga, v in zip(self._grad_accums, self.trainable_variables)]
            self.optimizer.apply_gradients(grads_and_vars)

            for ga in self._grad_accums:
                ga.assign(tf.zeros_like(ga))
            self._accum_step_counter.assign(0)
            return tf.constant(0)

        def _no_apply():
            return tf.constant(0)

        tf.cond(tf.equal(self._accum_step_counter, self.accum_steps), _apply, _no_apply)

        for metric in self.metrics:
            if metric.name == "loss":
                metric.update_state(loss_real)
            else:
                metric.update_state(y, y_pred)

        logs = {m.name: m.result() for m in self.metrics}
        logs.setdefault("loss", loss_real)
        return logs


# }}}


def _image_mode(path):
    """ PIL mode of an image, or None if it can not be opened """
    try:
        with Image.open(path) as im:
            return im.mode
    except Exception:
        return None


class NN:

    def __init__(self, network, model_name=None, shape=(512,512,3),
                 inference=False, initial_weights=None):
        # {{{
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
        self.model_dir = os.path.join(base_dir, 'aletheia-models')
        self.model_name = model_name
        self.shape = shape
        self.network = network
        self.inference = inference

        self.acc_grad = 1
        self.div255 = True
        self.subset = None
        self.opt = optimizers.Adamax(learning_rate=1e-3) 
        self.steps_train_limit = None
        self.use_pairs = False
        self.use_pairs_prob = 0.8
        self.shift_aug = False
        self.reduce_lr = False

        if network == "effnetb0":
            self.model = self.create_model_effnetb0()
            self.steps_train_limit = 1000
            self.acc_grad = 1
            self.use_pairs = False
            self.subset = None
            self.steps_train_limit = 1000
            #self.opt = optimizers.Adamax(learning_rate=1e-4) # nan suniw
            #self.opt = optimizers.Adamax(learning_rate=1e-5) # nan suniw

            # XXX SISUNIW
            #self.use_pairs = True 
            #self.use_pairs_prob = 0.5


        elif network == "srnet":
            self.model = self.create_model_srnet()
            self.opt = optimizers.Adamax(learning_rate=1e-3) 
            self.acc_grad = 1
            self.use_pairs = False
            self.use_pairs_prob = 0.8
            self.subset = None
            self.steps_train_limit = 1000

        elif network == "srnet-shift-pairs":
            # "srnet-shift" trained with cover/stego pairs (same basename)
            # in the same batch, as in the original SRNet. Helps escaping
            # the initial 0.5 plateau. Pairs share rot/flip/shift.
            self.model = self.create_model_srnet()
            self.opt = optimizers.Adamax(learning_rate=1e-3)
            self.acc_grad = 1
            self.use_pairs = True
            self.use_pairs_prob = 1.0
            self.subset = None
            self.steps_train_limit = 1000
            self.shift_aug = True
            self.reduce_lr = True

        elif network == "effnetb0-shift":
            # Same as "effnetb0" with cyclic shifts (multiples of 8 px)
            # added to the rotation/flip augmentation.
            self.model = self.create_model_effnetb0()
            self.acc_grad = 1
            self.use_pairs = False
            self.subset = None
            self.steps_train_limit = 1000
            self.shift_aug = True
            self.reduce_lr = True

        elif network == "srnet-shift":
            # Same as "srnet" with cyclic shifts (multiples of 8 px)
            # added to the rotation/flip augmentation.
            self.model = self.create_model_srnet()
            self.opt = optimizers.Adamax(learning_rate=1e-3)
            self.acc_grad = 1
            self.use_pairs = False
            self.use_pairs_prob = 0.8
            self.subset = None
            self.steps_train_limit = 1000
            self.shift_aug = True
            self.reduce_lr = True

        else:
            print("NN __init__ Error: network not found")
            sys.exit(1)


        if self.acc_grad>1:
            self.model = AccumulatingModel(accum_steps=self.acc_grad, inputs=self.model.inputs, outputs=self.model.outputs)

        if model_name:
            model_path = resolve_model_path(self.model_dir, self.model_name+'-best', required=False)
            if model_path is not None:
                print("Loading", model_path, "...")
                self.model.load_weights(model_path)
            elif initial_weights:
                if not os.path.isfile(initial_weights):
                    raise FileNotFoundError(
                        f"Initial weights not found: {initial_weights}")
                print("Initializing with", initial_weights, "...")
                self.model.load_weights(initial_weights)
            else:
                print("New model:", os.path.join(self.model_dir, self.model_name+'-best.keras'))

        self.replace_method = False

        if self.replace_method:
            print("WARNING! replace_method enabled")
            self.replace_base_str = "NSF5"
            self.replace_list = ['NSF5', 'JUNIW', 'STEGHIDE', 'OUTGUESS']

        # }}}

    def create_model_effnetb0(self):
        # {{{
        input_shape = self.shape

        from tensorflow.keras import layers as L, regularizers

        tf.config.optimizer.set_jit(False) 
        from tensorflow.keras import mixed_precision
        if self.inference:
            mixed_precision.set_global_policy('float32')
        else:
            mixed_precision.set_global_policy('mixed_float16')

        base_model = efn.EfficientNetB0(
            input_shape=input_shape,
            weights=None,
            include_top=False
        )

        init_path = os.path.join(self.model_dir, "effnetb0-init.h5")
        if not os.path.isfile(init_path):
            raise FileNotFoundError(f"Missing local EfficientNet weights: {init_path}")
        base_model.load_weights(init_path)

        model = tf.keras.Sequential([
            base_model,
            L.GlobalAveragePooling2D(),

            L.Dense(2, activation='softmax', dtype="float32")
            #L.Dense(1, activation="sigmoid", dtype="float32", name="out")
            ])
        return model
        # }}}

    def create_model_srnet(self):
        # {{{
        #tf.config.optimizer.set_jit(False)
        #from tensorflow.keras import mixed_precision
        #mixed_precision.set_global_policy('mixed_float16')

        from tensorflow.keras.models import Model
        from tensorflow.keras.layers import add, Dense, Dropout, Activation, Input, BatchNormalization
        from tensorflow.keras.layers import Conv2D, AveragePooling2D, GlobalAveragePooling2D
        from tensorflow.keras import optimizers
        from tensorflow.keras import initializers
        from tensorflow.keras import regularizers                                                                  

        # Deep Residual Network for Steganalysis of Digital Images. M. Boroumand, 
        # M. Chen, J. Fridrich. https://ws2.binghamton.edu/fridrich/Research/SRNet.pdf

        input_shape = self.shape


        inputs = Input(shape=input_shape)
        x = inputs

        conv2d_params = {
            'padding': 'same',
            'data_format': 'channels_last',
            'bias_initializer': initializers.Constant(0.2),
            'bias_regularizer': None,
            'kernel_initializer': initializers.VarianceScaling(),
            'kernel_regularizer': regularizers.l2(2e-4),
        }

        avgpool_params = {
            'padding': 'same',
            'data_format': 'channels_last',
            'pool_size': (3,3),
            'strides': (2,2)
        }

        bn_params = {
            'momentum': 0.9,
            'center': True,
            'scale': True
        }


        x = Conv2D(64, (3,3), strides=1, **conv2d_params)(x)
        x = BatchNormalization(**bn_params)(x)
        x = Activation("relu")(x)

        x = Conv2D(16, (3,3), strides=1, **conv2d_params)(x)
        x = BatchNormalization(**bn_params)(x)
        x = Activation("relu")(x)

        for i in range(5):
            y = x
            x = Conv2D(16, (3,3), **conv2d_params)(x)
            x = BatchNormalization(**bn_params)(x)
            x = Activation("relu")(x)
            x = Conv2D(16, (3,3), **conv2d_params)(x)
            x = BatchNormalization(**bn_params)(x)
            x = add([x, y])
            y = x


        for f in [16, 64, 128, 256]:
            y = Conv2D(f, (1,1), strides=2, **conv2d_params)(x)
            y = BatchNormalization(**bn_params)(y)
            x = Conv2D(f, (3,3), **conv2d_params)(x)
            x = BatchNormalization(**bn_params)(x)
            x = Activation("relu")(x)
            x = Conv2D(f, (3,3), **conv2d_params)(x)
            x = BatchNormalization(**bn_params)(x)
            x = AveragePooling2D(**avgpool_params)(x)
            x = add([x, y])

        x = Conv2D(512, (3,3), **conv2d_params)(x)
        x = BatchNormalization(**bn_params)(x)
        x = Activation("relu")(x)
        x = Conv2D(512, (3,3), **conv2d_params)(x)
        x = BatchNormalization(**bn_params)(x)

        x = GlobalAveragePooling2D()(x)


        x = Dense(2, 
            use_bias=False,
            kernel_initializer=initializers.RandomNormal(mean=0., stddev=0.01)
        )(x)

        x = Activation('softmax')(x)

        predictions = x

        model = Model(inputs=inputs, outputs=predictions)




        return model
        # }}}

    def _random_shift_offsets(self, shape):
        # {{{
        # Random cyclic shift over the full image size on each axis,
        # restricted to multiples of 8 px so the 8x8 JPEG block grid stays
        # aligned (every block-grid position can be reached).
        block = 8
        dy = random.randrange(0, max(shape[0], block), block)
        dx = random.randrange(0, max(shape[1], block), block)
        return dy, dx
        # }}}

    def rot_flip(self, I):
        # {{{
        rot = random.randint(0,3)
        if random.random() < 0.5:
            I = np.rot90(I, rot)
        else:
            I = np.flip(np.rot90(I, rot), axis=1)
        if self.shift_aug:
            dy, dx = self._random_shift_offsets(I.shape)
            I = np.roll(I, shift=(dy, dx), axis=(0, 1))
        return I
        # }}}

    def rot_flip_pair(self, I1, I2):
        # {{{
        rot = random.randint(0,3)
        if random.random() < 0.5:
            I1 = np.rot90(I1, rot)
            I2 = np.rot90(I2, rot)
        else:
            I1 = np.flip(np.rot90(I1, rot), axis=1)
            I2 = np.flip(np.rot90(I2, rot), axis=1)
        if self.shift_aug:
            dy, dx = self._random_shift_offsets(I1.shape)
            I1 = np.roll(I1, shift=(dy, dx), axis=(0, 1))
            I2 = np.roll(I2, shift=(dy, dx), axis=(0, 1))
        return I1, I2
        # }}}

    @staticmethod
    def _stego_sets(stego_list):
        # {{{
        if (len(stego_list) > 0 and
            isinstance(stego_list[0], (list, tuple, np.ndarray))):
            return stego_list
        return [stego_list]
        # }}}

    @classmethod
    def _random_stego(cls, stego_list):
        # {{{
        stego_sets = cls._stego_sets(stego_list)
        if len(stego_sets) == 1:
            return random.choice(stego_sets[0])
        return random.choice(random.choice(stego_sets))
        # }}}

    def train_generator(self, cover_list, stego_list, batch):
        # {{{
        while True:
            bs = batch//2
            C, S = [], []

            while bs>0:
                try:
                    C_path = random.choice(cover_list)
                    S_path = self._random_stego(stego_list)
                    if self.use_pairs and random.random() < self.use_pairs_prob:
                        basename = os.path.basename(C_path)
                        dirname = os.path.dirname(S_path)
                        S_path = os.path.join(dirname, basename)
                        Ic, Is = self.rot_flip_pair(imread(C_path), imread(S_path))
                    else:
                        if self.replace_method:
                           S_path = S_path.replace(self.replace_base_str,
                                                   random.choice(self.replace_list))
                        Ic = self.rot_flip(imread(C_path))
                        Is = self.rot_flip(imread(S_path))

                    if Ic.shape!=self.shape or Is.shape!=self.shape:
                        #print("WARNING: wrong shape", Is.shape)
                        continue
                    C.append(Ic)
                    S.append(Is)
                    bs -= 1
                except Exception as e:
                    #print("NN train_generator Warning: cannot read image:", C_path, S_path)
                    print(e)
                    continue

            if self.div255:
                X = np.vstack((C,S)).astype('float32')/255
            else:
                X = np.vstack((C,S)).astype('float32')

            y = np.hstack(([0]*len(C), [1]*len(S)))

            if self.use_pairs:
                # Break cover–stego pairing at batch level to avoid 
                # shortcut learning and early overfitting.
                p = np.random.permutation(len(y))
                X = X[p]
                y = y[p]

            Y = to_categorical(y, 2)
            yield X, Y
        # }}}

    def valid_generator(self, cover_list, stego_list, batch):
        # {{{
        stego_sets = self._stego_sets(stego_list)
        multiple_stego_sets = len(stego_sets) > 1
        if not multiple_stego_sets and len(cover_list) != len(stego_sets[0]):
            print("NN valid_generator error: we expect same number of cover and stego images")
            sys.exit(1)
        if len(cover_list)*2 % batch != 0:
            print("NN valid_generator error: wrong batch size")
            sys.exit(1)

        C, S = [], []
        bs = batch//2
        while True:
            for i in range(len(cover_list)):
                try:
                    C_path = cover_list[i]
                    if multiple_stego_sets:
                        S_path = self._random_stego(stego_sets)
                    else:
                        S_path = stego_sets[0][i]

                    if self.replace_method:
                       S_path = S_path.replace(self.replace_base_str,
                                               random.choice(self.replace_list))

                    Ic = imread(C_path)
                    Is = imread(S_path)
                    if Ic.shape!=self.shape or Is.shape!=self.shape:
                        #print("NN valid_generator warning: wrong shape:", C_path, S_path)
                        continue
                except KeyboardInterrupt:
                    sys.exit(0)
                except:
                    #print("NN valid_generator warning: cannot read image:", C_path, S_path, i)
                    continue

                C.append(Ic)
                S.append(Is)
                bs -= 1
                if bs == 0:
                    if self.div255:
                        X = np.vstack((C,S)).astype('float32')/255
                    else:
                        X = np.vstack((C,S)).astype('float32')
                    y = np.hstack(([0]*len(C), [1]*len(S)))
                    Y = to_categorical(y, 2)
                    yield X, Y
                    C, S = [], []
                    bs = batch//2
        # }}}

    @staticmethod
    def _patch_starts(image_size, patch_size):
        # {{{
        if image_size <= patch_size:
            return [0]

        starts = list(range(0, image_size-patch_size+1, patch_size))
        last = image_size-patch_size
        if starts[-1] != last:
            starts.append(last)
        return starts
        # }}}

    def _array_patches(self, image):
        # {{{
        """ Patches of self.shape covering the whole image. An image smaller
            than a patch is padded by mirroring it: zero padding adds a large
            flat area that the models do not expect (on 232x232 ALASKA2 crops,
            the LSBM model missed every stego image at payload 0.40) """
        if len(image.shape) != 3:
            raise ValueError("expected an image with channels")

        pad_rows = max(0, self.shape[0]-image.shape[0])
        pad_cols = max(0, self.shape[1]-image.shape[1])
        if pad_rows or pad_cols:
            image = np.pad(image, ((0, pad_rows), (0, pad_cols), (0, 0)),
                           mode="symmetric")

        row_starts = self._patch_starts(image.shape[0], self.shape[0])
        col_starts = self._patch_starts(image.shape[1], self.shape[1])
        channel_count = min(image.shape[2], self.shape[2])

        for row in row_starts:
            for col in col_starts:
                patch = np.zeros(self.shape, dtype=image.dtype)
                height = min(self.shape[0], image.shape[0]-row)
                width = min(self.shape[1], image.shape[1]-col)
                patch[:height, :width, :channel_count] = \
                    image[row:row+height, col:col+width, :channel_count]
                yield patch
        # }}}

    def _image_patches(self, path):
        # {{{
        try:
            yield from self._array_patches(imread(path))

        except Exception as e:
            print(str(e))
            print("NN prediction warning: cannot read image:", path)
            yield np.zeros(self.shape)
        # }}}

    def pred_generator(self, image_list, batch):
        # {{{
        images = []
        for f in image_list:
            img = np.zeros(self.shape)
            try:
                I = imread(f)

                # This function must support images with variable size
                # Note that with big images we are only analyzing a small part
                d0 = min(I.shape[0], self.shape[0])
                d1 = min(I.shape[1], self.shape[1])
                d2 = min(I.shape[2], self.shape[2])
                img[:d0, :d1, :d2] = I[:d0, :d1, :d2]
                #img = self.rot_flip(img) # XXX

            except Exception as e:
                print(str(e))
                print("NN pred_generator warning: cannot read image:", f)

            images.append(img)

            if len(images)==batch:
                if self.div255:
                    X = np.array(images).astype('float32')/255
                else:
                    X = np.array(images).astype('float32')
                yield (X,)
                images = []

        if len(images)>0:
            if self.div255:
                X = np.array(images).astype('float32')/255
            else:
                X = np.array(images).astype('float32')
            yield (X,)
        # }}}

    def train(self,
              trn_C_list, trn_S_list, trn_batch,
              val_C_list, val_S_list, val_batch,
              max_epochs, early_stopping):
        # {{{
      
        if self.subset != None:
            trn_C_list = trn_C_list[:self.subset]
            trn_S_list = [
                files[:self.subset]
                for files in self._stego_sets(trn_S_list)
            ]
            if len(trn_S_list) == 1:
                trn_S_list = trn_S_list[0]

        #opt = optimizers.Adamax(learning_rate=0.0001) # XXX
        self.model.compile(loss='categorical_crossentropy', optimizer=self.opt, metrics=['accuracy'])
        #self.model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy', tf.keras.metrics.AUC(name="auc")])

        cb_checkpoint = callbacks.ModelCheckpoint(
            self.model_dir+"/"+self.model_name+'-{epoch:03d}-{accuracy:.4f}-{val_accuracy:.4f}.keras',
            #self.model_dir+"/"+self.model_name+'-{epoch:03d}-{loss:.4f}-{val_loss:.4f}-{val_accuracy:.4f}.keras',
            save_best_only=True,
            monitor='val_accuracy',
            #monitor='val_loss',
            mode='max'
            #mode='min',
        )

        cb_checkpoint_best = callbacks.ModelCheckpoint(
            self.model_dir+"/"+self.model_name+'-best.keras',
            save_best_only=True,
            monitor='val_accuracy',
            #monitor='val_loss',
            mode='max'
            #mode='min',
        )

        cb_checkpoint_last = callbacks.ModelCheckpoint(
            self.model_dir + "/" + self.model_name + "-last.keras",
            save_best_only=False,   # guarda en cada epoch
            save_weights_only=False,
            verbose=0
        )


        cb_earlystopping = callbacks.EarlyStopping(
            monitor='val_accuracy',
            #monitor='val_loss',
            mode='max',
            #mode='min',
            verbose=2,
            patience=early_stopping
        )


        callbacks_list = [
            cb_checkpoint,
            cb_checkpoint_best,
            cb_checkpoint_last,
            cb_earlystopping
        ]

        if self.reduce_lr:
            # Halve the learning rate when val_accuracy stalls, so the
            # validation curve settles instead of oscillating at a fixed LR.
            callbacks_list.append(callbacks.ReduceLROnPlateau(
                monitor='val_accuracy',
                mode='max',
                factor=0.5,
                patience=4,
                min_lr=1e-5,
                verbose=1
            ))

        #callbacks_list = [] # XXX

        trn_S_sets = self._stego_sets(trn_S_list)
        val_S_sets = self._stego_sets(val_S_list)
        trn_S_len = (len(trn_S_sets[0]) if len(trn_S_sets) == 1
                     else len(trn_C_list))
        val_S_len = (len(val_S_sets[0]) if len(val_S_sets) == 1
                     else len(val_C_list))
        steps_train = int((len(trn_C_list)+trn_S_len)/trn_batch)
        g_train = self.train_generator(trn_C_list, trn_S_list, trn_batch)
        steps_train = (len(trn_C_list)+trn_S_len)//trn_batch
        steps_train -= steps_train%2

        if self.steps_train_limit:
            steps_train = self.steps_train_limit

        steps_valid = int((len(val_C_list)+val_S_len)/val_batch)
        g_valid = self.valid_generator(val_C_list, val_S_list, val_batch)

        self.model.fit(g_train, steps_per_epoch=steps_train,
                  validation_data=g_valid, validation_steps=steps_valid,
                  callbacks=callbacks_list, epochs=max_epochs)
        # }}}

    def _rgb_copy(self, path, rgb):
        # {{{
        """ Lossless (PNG) RGB copy of `path` in a temporary directory removed
            at exit. The original name is kept, with ".png" appended if it has
            another extension. """
        import atexit
        from imageio import imwrite
        if getattr(self, "_rgb_copy_dir", None) is None:
            self._rgb_copy_dir = tempfile.mkdtemp()
            atexit.register(shutil.rmtree, self._rgb_copy_dir, True)
        name = os.path.basename(path)
        if os.path.splitext(name)[1].lower() != ".png":
            name += ".png"
        dst = os.path.join(self._rgb_copy_dir, name)
        imwrite(dst, rgb)
        if getattr(self, "_rgb_copy_source", None) is None:
            self._rgb_copy_source = {}
        self._rgb_copy_source[dst] = path
        return dst
        # }}}

    def source_path(self, path):
        # {{{
        """ Original file of a path returned by filter_images(). """
        return getattr(self, "_rgb_copy_source", {}).get(path, path)
        # }}}

    def filter_images(self, files):
        # {{{
        files_ok = []
        for f in files:
            try:
                img = imread(f)
            except:
                print("WARNING: cannot read, image ignored:", f)
                continue

            type_error = utils.image_type_error(f)
            if type_error:
                print("WARNING: image ignored:", f, ",", type_error)
                continue

            if utils.is_palette_image(f):
                print("WARNING: image ignored:", f, ",", utils.PALETTE_ERROR)
                continue

            if not utils.is_8bit_image(f):
                print("WARNING: image ignored:", f, ", images with more than 8 bits per sample are not supported")
                continue

            # CMYK images also have four channels, but none of them is RGB
            if img.ndim==3 and img.shape[2]==4 and _image_mode(f)=="CMYK":
                print("WARNING: image ignored:", f, ", CMYK images are not supported")
                continue

            # Alpha is not image content for steganalysis: analyze the color
            # channels of an RGBA image through a lossless RGB copy, so
            # prediction and embedding (DCI B sets) both see RGB.
            if (len(img.shape)==3 and self.shape[2]==3 and img.shape[2]==4):
                print("INFO: alpha channel ignored:", f)
                f = self._rgb_copy(f, img[:,:,:3])
                img = img[:,:,:3]

            if len(img.shape)!=3 or img.shape[2] != self.shape[2]:
                print("WARNING: image ignored:", f, ", expected number of channels:",
                       self.shape[2])
                continue

            """
            if (img.shape[0] < self.shape[0] or
                img.shape[1] < self.shape[1]):
                print("WARNING: image ignored:", f, ", image too small, expected:",
                       self.shape[0], "x", self.shape[1])
                continue
            """
            files_ok.append(f)
        return files_ok
        # }}}

    def load_model(self, model_path, quiet=False):
        # {{{
        if not os.path.isfile(model_path):
            print("ERROR: model file not found:", model_path)
            sys.exit(1)
        if not quiet:
            print("Loading", model_path, "...")
        self.model.load_weights(model_path)
        # }}}

    def predict(self, files, batch, verbose=None):
        # {{{
        files = list(files)
        if not files:
            return np.array([])

        verb = 1
        if len(files)<batch:
            verb = 0
        if verbose != None:
            verb = verbose
        batch = max(1, batch)

        prediction_sums = np.zeros(len(files), dtype='float64')
        patch_counts = np.zeros(len(files), dtype='int64')
        images, owners = [], []

        def predict_batch():
            X = np.asarray(images, dtype='float32')
            if self.div255:
                X /= 255
            values = self.model.predict(X, verbose=0)[:, -1]
            for owner, value in zip(owners, values):
                prediction_sums[owner] += value
                patch_counts[owner] += 1

        for file_index, path in enumerate(files):
            for patch in self._image_patches(path):
                images.append(patch)
                owners.append(file_index)
                if len(images) == batch:
                    predict_batch()
                    images, owners = [], []
            if verb:
                print("Predicting:", file_index+1, "/", len(files), end='\r')

        if images:
            predict_batch()
        if verb:
            print("")

        return prediction_sums/patch_counts
        # }}}

    def get_gradients_from_array(self, arr):
        # {{{
        batch = len(arr)
        targets = [[1,0]] * batch
        labels = tf.reshape(targets, (batch, 2))

        images = tf.cast(arr, tf.float32)/255
        loss_object = tf.keras.losses.BinaryCrossentropy()
        with tf.GradientTape() as tape:
            tape.watch(images)
            prediction = self.model(images, training=False)
            loss = loss_object(labels, prediction)
        gradient = tape.gradient(loss, images).numpy()

        return gradient
        # }}}



    def get_gradients(self, files, batch):
        # {{{
        if len(files)<batch:
            batch = 1

        targets = [[1,0]] * batch
        labels = tf.reshape(targets, (batch, 2))

        steps = len(files)//batch
        g1 = self.pred_generator(files[:steps*batch], batch)

        g2 = []
        if steps*batch<len(files):
            g2 = self.pred_generator(files[steps*batch:], 1)

        cnt = 0
        I = imread(files[0])
        gradients = np.zeros((len(files),)+I.shape).astype('float32') 
        for g in [g1, g2]:
            for images_batch in g:
                images_batch = tf.cast(images_batch, tf.float32)
                loss_object = tf.keras.losses.BinaryCrossentropy()
                with tf.GradientTape() as tape:
                    tape.watch(images_batch)
                    prediction = self.model(images_batch, training=False)
                    loss = loss_object(labels, prediction)
                gradient = tape.gradient(loss, images_batch).numpy()
                """
                if gradients is None:
                    gradients = gradient
                else:
                    gradients = np.concatenate((gradients, gradient), axis=0)
                """
                gradients[cnt:cnt+gradient.shape[0]] = gradient
                print("gradients:", cnt, "                \r", end='')
                cnt += gradient.shape[0]

        return gradients
        # }}}



# }}}

# {{{ UTILS

def resolve_model_path(model_dir, model_name, required=True):
    # {{{
    keras_path = os.path.join(model_dir, model_name+".keras")
    h5_path = os.path.join(model_dir, model_name+".h5")

    if os.path.isfile(keras_path):
        return keras_path
    if os.path.isfile(h5_path):
        return h5_path

    if required:
        print("ERROR: Model file not found.\n")
        print("Tried:", keras_path)
        print("Tried:", h5_path)
        print("")
        sys.exit(-1)

    return None
    # }}}

def load_model(nn, model_name):
    # {{{
    # Get the directory where the models are installed
    dir_path = os.path.dirname(os.path.realpath(__file__))
    dir_path = os.path.join(dir_path, os.pardir, 'aletheia-models')

    model_path = resolve_model_path(dir_path, model_name)
    nn.load_model(model_path, quiet=True)
    # }}}
    return nn


DCI_MIN_VARIANTS = 32

def _dci_transforms():
    # {{{
    """ (flip, rot, roll) combinations used by DCI-SI, identity first """
    return [(flip, rot, roll)
            for flip in [0, 1]
            for rot in [0, 1, 2, 3]
            for roll in [0, 128, 256, 384]]
    # }}}

def _dci_transform(I, flip, rot, roll):
    # {{{
    if flip:
        I = np.flip(I, axis=1)
    if rot:
        I = np.rot90(I, rot)
    if roll:
        I = np.roll(I, roll, axis=1)
    return I
    # }}}

def _dci_variant_plan(n_patches):
    # {{{
    """ List of (patch index, transform) pairs analyzed by DCI-SI.

    Every patch is used at least once. If there are fewer than
    DCI_MIN_VARIANTS patches, the remaining variants are obtained by
    cycling over the patches with the next transformation.
    Same plan as StegoScan (buildDciVariantPlan).
    """
    if n_patches >= DCI_MIN_VARIANTS:
        return [(p, (0, 0, 0)) for p in range(n_patches)]

    transforms = _dci_transforms()
    plan = []
    t = 0
    while len(plan) < DCI_MIN_VARIANTS:
        for p in range(n_patches):
            if len(plan) >= DCI_MIN_VARIANTS:
                break
            plan.append((p, transforms[t]))
        t += 1
    return plan
    # }}}

def dci_si_method(image_path, method, modelA=None, modelB=None):
    # {{{
    import shutil
    import tempfile
    import aletheialib.stegosim
    import aletheialib.models
    import numpy as np
    from imageio import imread

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    fn_sim=aletheialib.stegosim.embedding_fn(method)
    method = method.replace("-sim", "")

    embed_fn_saving = aletheialib.stegosim.is_embed_fn_saving(method)

    # Make some replacements to adapt the name of the method with the name
    # of the model file
    method = method.replace("-color", "")
    method = method.replace("j-uniward", "juniw")
    method = method.replace("s-uniward", "uniw")


    A_dir=tempfile.mkdtemp()
    shutil.copy(image_path, A_dir)

    B_dir=tempfile.mkdtemp()
    aletheialib.stegosim.embed_message(fn_sim, A_dir, "0.40", B_dir, 
                                       embed_fn_saving=embed_fn_saving, show_debug_info=False)

    A_nn = aletheialib.models.NN("effnetb0", inference=True)
    B_nn = aletheialib.models.NN("effnetb0", inference=True)
    A_files = glob.glob(os.path.join(A_dir, '*'))
    B_files = glob.glob(os.path.join(B_dir, '*'))

    if len(B_files)==0:
        print("ERROR: Cannot prepare the B set", image_path, B_files, method, "embed_fn_saving=", embed_fn_saving)
        sys.exit(1)

    
    if modelA!=None and modelB!=None:
        A_nn.load_model(modelA, quiet=True)
        B_nn.load_model(modelB, quiet=True)
        
    else:
        A_nn = load_model(A_nn, "effnetb0-A-alaska2-"+method)
        B_nn = load_model(B_nn, "effnetb0-B-alaska2-"+method)

    A = imread(A_files[0])
    B = imread(B_files[0])
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("expected a color image: " + image_path)
    if A.shape[:2] != B.shape[:2]:
        raise ValueError(f"cover and simulated stego sizes differ: {A.shape} != {B.shape}")

    # The whole image is analyzed: it is split into patches covering it
    # completely, and each (patch, transformation) pair is a DCI variant
    A_patches = list(A_nn._array_patches(A))
    B_patches = list(A_nn._array_patches(B))
    plan = _dci_variant_plan(len(A_patches))

    aa = []
    ab = []
    bb = []
    ba = []
    batch = 16
    for start in range(0, len(plan), batch):
        At, Bt = [], []
        for patch_idx, transform in plan[start:start+batch]:
            At.append(_dci_transform(A_patches[patch_idx], *transform))
            Bt.append(_dci_transform(B_patches[patch_idx], *transform))
        Ax = np.array(At).astype('float32')/255
        Bx = np.array(Bt).astype('float32')/255

        aa.extend(A_nn.model.predict(Ax, verbose=0)[:, -1])
        ab.extend(A_nn.model.predict(Bx, verbose=0)[:, -1])
        bb.extend(B_nn.model.predict(Bx, verbose=0)[:, -1])
        ba.extend(B_nn.model.predict(Ax, verbose=0)[:, -1])

    aa_mean = np.mean(aa)
    aa = np.array(np.round(aa)).astype('uint8')
    ab = np.array(np.round(ab)).astype('uint8')
    bb = np.array(np.round(bb)).astype('uint8')
    ba = np.array(np.round(ba)).astype('uint8')

    inc = ( (aa!=bb) | (ba!=0) | (ab!=1) ).astype('uint8') 
    dci_pred_score = round(1-float(np.sum(inc==1))/(2*len(aa)),3)


    shutil.rmtree(A_dir)
    shutil.rmtree(B_dir)

    return dci_pred_score, aa_mean
    # }}}


# }}}
