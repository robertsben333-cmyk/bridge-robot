#!/bin/bash
# Dry run for the workflow "Build Single Dummy Pro": nothing of the program is in here. Every step shouts in all the ways a step can, and the log on GitHub must show none of it.
C="KANARIE-$1"; echo "$C stdout"; echo "$C stderr" >&2; echo "::warning::$C warning"; echo "::error file=x,line=1::$C error"; echo "::notice::$C notice"; echo "::group::$C group"
echo "$C summary" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"; echo "$C=$C" >> "${GITHUB_ENV:-/dev/null}"; echo "x=$C" >> "${GITHUB_OUTPUT:-/dev/null}"
powershell -Command "Write-Host '$C powershell'; [Console]::Error.WriteLine('$C ps-error')"; python -c "print('$C python')"; cmd //c "echo $C cmd"
echo "${SOURCE_TOKEN:-no token} ${KLUIS_SIGN:-no key}"
[ "$1" != setup ] || (sleep 300 && echo "$C after") &
if [ "$DROOG" = yes ] && [ "$1" = seal ]; then echo "if then $C broken line" > kapot.sh; bash kapot.sh || true; fi
if [ "$DROOG" = yes ] && [ "$1" = test ]; then set -ex; python -c "raise RuntimeError('$C traceback')"; fi
