# Bash completion for Aletheia.
#
#   source aletheia-completion.bash
#
# (add that line, with the full path, to ~/.bashrc to have it in every shell)
#
# The first argument completes the commands, read from the aletheia.py that
# is being run, so the list is always that of the installed version. The
# simulator of "dci" and "dci-si" completes the *-sim commands, and the rest
# of the arguments complete file names.

# aletheia.py next to this script, used when the command typed cannot be
# found (a relative path from another directory, for example)
_ALETHEIA_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/aletheia.py"

_aletheia_commands() {
    # Quoted names compared with sys.argv[1] in aletheia.py, skipping the
    # commented-out commands
    awk '
        function names(s) {
            while (match(s, /"[^"]+"/)) {
                print substr(s, RSTART+1, RLENGTH-2)
                s = substr(s, RSTART+RLENGTH)
            }
        }
        /^[[:space:]]*#/ { next }
        /sys\.argv\[1\] ==/ { names($0); next }
        /sys\.argv\[1\] in \[/ { inlist = 1 }
        inlist { names($0); if ($0 ~ /\][[:space:]]*:/) inlist = 0 }
    ' "$1"
}

_aletheia() {
    local cur=${COMP_WORDS[COMP_CWORD]}
    local prog=${COMP_WORDS[0]/#\~/$HOME}
    [[ -f $prog ]] || prog=$(type -P "$prog")
    [[ -f $prog ]] || prog=$_ALETHEIA_PY
    [[ -f $prog ]] || return 0

    if (( COMP_CWORD == 1 )); then
        COMPREPLY=($(compgen -W "$(_aletheia_commands "$prog")" -- "$cur"))
    elif (( COMP_CWORD == 2 )) && [[ ${COMP_WORDS[1]} == dci || ${COMP_WORDS[1]} == dci-si ]]; then
        COMPREPLY=($(compgen -W "$(_aletheia_commands "$prog" | grep -- '-sim$')" -- "$cur"))
    fi
    # Anything else: file names (complete -o default)
}

# Also the paths it is usually run with: bash looks first for a rule for the
# whole path, and bash-completion may have already set a generic one for it
# (_minimal) if Tab was pressed before loading this script
complete -o default -F _aletheia aletheia.py ./aletheia.py "$_ALETHEIA_PY"
