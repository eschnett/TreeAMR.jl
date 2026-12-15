#!/bin/sh
# Runs a command under perf, counting or sampling only between the
# command's own `enable` and `disable` (perf's `--control` fifos, which
# `bench/fill_probe.jl` drives through `TREEAMR_PROBE_PERFCTL`), so that
# compilation is left out. For a SimLaunch run's `prefix`
# (`jobs/ka010-probe.toml`):
#
#     sh bench/perfwrap.sh stat|record|none <command>...
#
# Prints `kernel.perf_event_paranoid` first, and runs the command without
# perf when it is above 0 or perf is missing. `record` prints the report
# into the log and deletes `perf.data`: the report has to be made on the
# node, where the PoCL kernels' shared objects are.
mode=$1; shift
p=$(cat /proc/sys/kernel/perf_event_paranoid)
echo "# perf_event_paranoid=$p"
if [ "$mode" = none ] || [ "${p:-9}" -gt 0 ] || ! command -v perf >/dev/null; then
    echo "# without perf"
    exec "$@"
fi
perf --version
rm -f perfctl perfack
mkfifo perfctl perfack
export TREEAMR_PROBE_PERFCTL=perfctl,perfack
if [ "$mode" = stat ]; then
    perf stat -D -1 --control fifo:perfctl,perfack \
        -e task-clock,context-switches,cpu-migrations,cycles,instructions,page-faults "$@"
    st=$?
else
    perf record -D -1 --control fifo:perfctl,perfack -F 1999 -g -o perf.data "$@"
    st=$?
    echo "# perf report by dso"
    perf report -i perf.data --no-children --sort dso --stdio 2>&1 |
        grep -v '^#' | grep -v '^$' | head -30
    echo "# perf report by dso,sym"
    perf report -i perf.data --no-children --sort dso,sym -g none --stdio 2>&1 |
        grep -v '^#' | grep -v '^$' | head -80
    echo "# perf report, callers of the hot symbols"
    perf report -i perf.data --no-children --sort dso,sym --percent-limit 3 --stdio 2>&1 |
        grep -v '^$' | head -300
    rm -f perf.data
fi
rm -f perfctl perfack
exit $st
