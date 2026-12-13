#!/usr/bin/env bash
# Invoke from the llama-cpp checkout. Without --load, runs only the CPU control.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# shellcheck source=/dev/null
source tools/local/env.sh
umask 077
load=0
if [[ ${1:-} == --load ]]; then load=1; shift; fi
matrix=0
worker_smoke=0
if [[ ${1:-} == --worker-smoke ]]; then
    [[ $load == 1 && $# == 1 ]] || exit 2
    worker_smoke=1; shift
    set -- --matrix 24 0 4 q4m
fi
if [[ ${1:-} == --matrix ]]; then matrix=1; shift; fi
window=0
if [[ ${1:-} == --window ]]; then
    [[ $load == 1 && $matrix == 1 ]] || { echo '--window requires --load --matrix' >&2; exit 2; }
    window=1; shift
fi
residency=0
if [[ ${1:-} == --residency ]]; then
    [[ $load == 1 && $matrix == 0 && $# == 1 ]] || exit 2
    residency=1; shift
fi
case $# in 0|1|2|3|4) ;; *) echo 'Usage: bash run-cix.sh --load --residency | [--load] [--matrix] [--window] [width] [first-expert] [groups] [tensor or matrix pack]' >&2; exit 2;; esac
width=${1:-1}
expert=${2:-0}
groups=${3:-1}
tensor=${4:-all}
[[ $expert =~ ^(0|[1-9][0-9]{0,2})$ && $groups =~ ^(1|4|8)$ ]] || exit 2
if [[ $matrix == 1 ]]; then
    [[ $width =~ ^(24|32|48|96)$ && $tensor =~ ^(q4m|q4f)$ ]] || exit 2
else
    [[ $width =~ ^(1|2|8|32)$ && $tensor =~ ^(all|iq4_xs|q4_k)$ ]] || exit 2
fi
((expert + (groups - 1)*7 + window < 256)) || exit 2
host=${CIX_SSH_HOST:-cix-acpi}
[[ $host =~ ^[[:alnum:]][[:alnum:].@_-]*$ ]] || exit 2
here=benchmarks/cix-p1/qwen4-zhouyi
{
    printf 'load=%q\nmatrix=%q\nwindow=%q\nwidth=%q\nexpert=%q\ngroups=%q\ntensor=%q\n' "$load" "$matrix" "$window" "$width" "$expert" "$groups" "$tensor"
    printf 'residency=%q\ncompiler_package=%q\n' "$residency" "${CIX_REMOTE_COMPILER_PACKAGE:-}"
    printf 'fixture=%q\nworker_smoke=%q\n' "${CIX_REMOTE_FIXTURE:-}" "$worker_smoke"
    printf 'source <(printf %%s %q |base64 -d)\n' "$(base64 -w0 tools/local/project-tmp.sh)"
    cat <<'PREP'
set -euo pipefail
export LC_ALL=C
umask 077
root=$(project_tmp_resolve llama-cpp)
project_tmp_init "$root"
mkdir -p "$root/runs/zhouyi-bringup"
run=$(mktemp -d "$root/runs/zhouyi-bringup/expert.XXXXXXXX")
trap 'rm -rf -- "$run"' EXIT
PREP
    for f in tools/local/project-tmp.sh tools/local/env.sh "$here"/{expert.c,expert.cl,screen.py,matrix.py,residency.py,worker.py,worker-smoke.py} ggml/src/ggml-common.h ggml/include/{ggml.h,ggml-cpu.h,ggml-backend.h,ggml-alloc.h,gguf.h}; do
        # The remote shell expands $run.
        # shellcheck disable=SC2016
        printf 'printf %%s %q |base64 -d >"$run/%s"\n' "$(base64 -w0 "$f")" "${f##*/}"
    done
    cat <<'REMOTE'
source "$run/env.sh"
export TMPDIR="$run" TMP="$run" TEMP="$run"
unit=llama-qwen4-cix-p1.service
base=http://127.0.0.1:9931
npu=/sys/bus/platform/devices/CIXH4000:00
k=6.18.65-current-cix-p1
bin="$HOME/.local/lib/llama-qwen4/5fd1bc2-adaptive-wide127-ranked/bin"
model="$HOME/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
test "$(uname -r)" = "$k"
check_idle() {
    curl -fsS --max-time 2 "$base/slots" | /usr/bin/python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if len(s)==4 and {v["id"] for v in s}=={0,1,2,3} and all(v["is_processing"] is False for v in s) else "serving slots busy or unavailable")'
}
check_idle
cd "$run"
export LD_LIBRARY_PATH="$bin"
nice -n 19 taskset -c 2 cc -O3 -Wall -Wextra -Werror -fopenmp -fPIC -shared -o expert.so expert.c -Wl,-z,defs -L"$bin" -lggml-cpu -lggml-base
cmd=(/usr/bin/python3 -B "$run/screen.py" --model "$model" --library "$run/expert.so" --width "$width" --expert "$expert" --groups "$groups" --tensor "$tensor")
fetch() { curl -fsSL --retry 1 --max-time 40 "$1" -o "$3"; printf '%s  %s\n' "$2" "$3" |sha256sum -c -; }
if [[ $matrix == 1 ]]; then
    fetch 'https://files.pythonhosted.org/packages/85/c5/e19c8f99d83fd377ec8c7e0cf627a8049746da54afc24ef0a0cb73d5dfb5/numpy-2.2.6-cp313-cp313-manylinux_2_17_aarch64.manylinux2014_aarch64.whl' f92729c95468a2f4f15e9bb94c432a9229d0d50de67304399627a943201baa2f numpy.whl
    /usr/bin/python3 -B -m zipfile -e numpy.whl python
    export PYTHONPATH="$run/python" OPENBLAS_NUM_THREADS=1
    cmd=(/usr/bin/python3 -B "$run/matrix.py" --model "$model" --library "$run/expert.so" --rows "$width" --expert "$expert" --groups "$groups" --pack "$tensor")
    if [[ $window == 1 ]]; then cmd+=(--window); fi
    if [[ -n $fixture ]]; then
        [[ $fixture == /* && -f $fixture && $window == 0 && $width == 24 && $groups == 4 ]]
        cmd+=(--fixture "$fixture")
    fi
elif [[ $width == 32 ]]; then
    # Keep reference checking and warm-up within the existing freeze window.
    cmd+=(--reps 3)
fi
if [[ $load == 1 ]]; then
    fetch 'https://github.com/Reonarudo/sky1-zhouyi-v3-driver/releases/download/v6.2.0-1%2Bzv3.2/cix-npu-driver-dkms_6.2.0-1%2Bzv3.2_all.deb' 5680f4f37888ed820246d29ebda087a00de10e735f63fdb7fc7d101883c345df driver.deb
    fetch 'https://codeload.github.com/Reonarudo/tinygrad/tar.gz/35d779018dc7bf4f4591c0f59ca2239593e1187d' b802c40491b8d20332cc08ba69220525a7394ffe775d6681a94b5a9503697f8d tinygrad.tar.gz
    # The allocation-only probe does not compile or launch a kernel.
    if [[ $residency == 0 ]]; then
        # The vendor archive may throttle large downloads. Finish this before freezing the service.
        compiler_url='https://archive.cixtech.com/debian/pool/main/c/cix-npu-onnxruntime/cix-npu-onnxruntime_2.0.0_arm64.deb'
        if [[ -n $compiler_package ]]; then
            [[ $compiler_package == /* && -f $compiler_package ]]
            cp -- "$compiler_package" compiler.deb
        elif ! curl -fsSL --max-time 60 "$compiler_url?full=2.0.0" -o compiler.deb; then
            compiler_length=137032932
            export compiler_url compiler_length
            # Independent bounded ranges avoid restarting a throttled full download.
            seq -w 0 16 | xargs -P 8 -n 1 bash -euc '
                first=$((10#$1 * 8388608)); last=$((first + 8388607))
                if ((last >= compiler_length)); then last=$((compiler_length - 1)); fi
                curl -fsSL --range "$first-$last" --max-time 70 --retry 1 \
                    "$compiler_url?segment=$first" -o "compiler.$1.part"
                test "$(stat -c %s "compiler.$1.part")" = "$((last - first + 1))"
            ' _
            cat compiler.*.part >compiler.deb
            rm -- compiler.*.part
        fi
        printf '%s  %s\n' 17948cf8d4077f35ea504ac3192aacddaa44072f2c4a2cfea807d34ad3d75103 compiler.deb |sha256sum -c -
    fi
    dpkg-deb -x driver.deb payload
    src="$run/payload/usr/src/aipu-6.2.0-1+zv3.2"
    f="$src/armchina-npu/aipu_priv.c"
    test "$(grep -Fc 'aipu->misc.mode = 0666;' "$f")" = 1
    sed -i 's/aipu->misc.mode = 0666;/aipu->misc.mode = 0600;/' "$f"
    mkdir tiny compiler
    tar -xzf tinygrad.tar.gz --strip-components=1 -C tiny
    if [[ $residency == 0 ]]; then
        dpkg-deb --fsys-tarfile compiler.deb | tar -xf - -C compiler --wildcards './usr/share/cix/lib/onnxruntime/libaipu*.so*'
    fi
    export PYTHONPATH="$run/tiny${PYTHONPATH:+:$PYTHONPATH}" ZHOUYI_AIPU_HEADER="$src/armchina-npu/include/armchina_aipu.h"
    export ZHOUYI_TOOLCHAIN_DIR="$run/compiler/usr/share/cix/lib/onnxruntime" LIBCLANG_PATH=/usr/lib/llvm-19/lib/libclang-19.so.1
    mod="$src/aipu.ko"
    if ! (cd "$src" && timeout --kill-after=3s 100s nice -n 19 ionice -c3 taskset -c 2 make -j1 CC=aarch64-linux-gnu-gcc) >build.log 2>&1; then tail -45 build.log; exit 1; fi
    test "$(/sbin/modinfo -F vermagic "$mod" |cut -d' ' -f1)" = "$k"
    if [[ $residency == 1 ]]; then
        export ZHOUYI_TEXT_GM=0
        echo 'Checking allocation-only runtime imports'
        timeout 25s nice -n 10 taskset -c 2 /usr/bin/python3 -B -c 'from tinygrad.runtime.support.zhouyi.dev import RawDevice'
        cmd=(/usr/bin/python3 -B "$run/residency.py")
    else
        timeout 10s nice -n 19 taskset -c 2 /usr/bin/python3 -B -c 'from tinygrad.runtime.support.compiler_zhouyi import toolchain_lib; toolchain_lib()'
        if [[ $worker_smoke == 1 ]]; then
            cmd=(/usr/bin/python3 -B "$run/worker-smoke.py" "$model" "$run/expert.so")
        else
            cmd+=(--npu --require-npu)
        fi
    fi
else
    # Verify the explicit hardware request fails before opening model or CPU libraries.
    rc=0
    "${cmd[@]}" --npu --require-npu || rc=$?
    test "$rc" = 2
    cmd+=(--npu)
fi
boot=$(cat /proc/sys/kernel/random/boot_id)
pid=$(systemctl --user show -p MainPID --value "$unit")
check_bootfiles() { sudo -n /usr/bin/sha256sum /boot/grub/grub.cfg /boot/grub/grubenv /boot/initrd.img-"$k" /boot/vmlinuz-"$k" /etc/modprobe.d/blacklist-cix-acpi.conf; }
check_bootfiles >"$run/bootfiles.before"
watchdog="zhouyi-thaw-$$"
load_started=0
safe_to_unload=1
cleanup() {
    local rc=$? critical=1 tr
    trap - EXIT HUP INT TERM; set +e
    if [[ $load_started == 1 ]]; then
        sudo -n journalctl -k -b --after-cursor="$cursor" --no-pager -o short-iso >"$run/kernel.log"
        critical=$?
        if [[ $critical == 0 ]] && grep -iqE 'Oops|SMMU.*fault|F_TRANSLATION|hung task|job.*(timed out|timeout)' "$run/kernel.log"; then critical=1; fi
        tail -14 "$run/kernel.log"
        if [[ -d /sys/module/aipu ]]; then
            if [[ $safe_to_unload == 1 && $critical == 0 && $(cat /sys/module/aipu/refcnt) == 0 ]]; then
                timeout --kill-after=1s 5s sudo -n /sbin/rmmod aipu || rc=1
            else
                echo 'Module left loaded for inspection; unsafe to unload' >&2; rc=1
            fi
        fi
        if [[ -d /sys/module/aipu || -e /dev/aipu || -L "$npu/driver" ]]; then rc=1; else echo 'Zhouyi unloaded'; fi
        ((critical == 0)) || rc=1
    fi
    timeout --kill-after=1s 5s systemctl --user thaw "$unit"; tr=$?
    if [[ $tr != 0 || $(systemctl --user show -p FreezerState --value "$unit") != running ]]; then
        echo 'Thaw not verified; independent timer left armed' >&2; rc=1
    else
        systemctl --user stop "$watchdog.timer"
    fi
    if ! check_bootfiles >"$run/bootfiles.after" || ! cmp -s "$run/bootfiles.before" "$run/bootfiles.after"; then rc=1; else echo 'Boot files and boot blacklist unchanged'; fi
    if [[ $(cat /proc/sys/kernel/random/boot_id) != "$boot" || $(systemctl --user show -p MainPID --value "$unit") != "$pid" ]]; then rc=1; else echo "Boot ID and serving PID $pid unchanged"; fi
    curl -fsS --max-time 3 "$base/health" || rc=1; echo
    cd /; rm -rf -- "$run"
    exit "$rc"
}
# Directory lock serialises one-shot operator trials, without leaving a lock file.
exec 9<"$root/runs/zhouyi-bringup"
flock -n 9
test ! -d /sys/module/aipu && test ! -e /dev/aipu && test ! -L "$npu/driver"
systemctl --user is-active --quiet "$unit"
test "$pid" -gt 0
test "$(systemctl --user show -p FreezerState --value "$unit")" = running
curl -fsS --max-time 2 "$base/health" | /usr/bin/python3 -c 'import json,sys; assert json.load(sys.stdin)["status"] == "ok"'
systemd-run --user --quiet --collect --unit="$watchdog" --on-active=55s --timer-property=AccuracySec=1s /usr/bin/systemctl --user thaw "$unit"
trap cleanup EXIT
trap 'exit 130' HUP INT TERM
systemctl --user is-active --quiet "$watchdog.timer"
cursor=$(sudo -n journalctl -k -b -n 1 --show-cursor --no-pager -o cat |sed -n 's/^-- cursor: //p')
test -n "$cursor"
check_idle
echo 'All four slots idle'
timeout --kill-after=1s 4s systemctl --user freeze "$unit"
test "$(systemctl --user show -p FreezerState --value "$unit")" = frozen
if [[ $load == 1 ]]; then
    load_started=1
    safe_to_unload=0
    timeout --kill-after=2s 8s sudo -n /sbin/insmod "$mod"
    safe_to_unload=1
    test -c /dev/aipu && test "$(readlink -e "$npu/driver")" = /sys/bus/platform/drivers/armchina
    test "$(stat -c '%a:%u' /dev/aipu)" = 600:0
    sudo -n /usr/bin/chown "$(id -u)" /dev/aipu
fi
rc=0
safe_to_unload=0
timeout --kill-after=2s 28s "${cmd[@]}" || rc=$?
echo "Operator exit: $rc"
# Device exceptions and timeouts need read-only diagnosis before attempting removal.
if [[ $rc == 0 || $load == 0 ]]; then safe_to_unload=1; fi
exit "$rc"
REMOTE
} | timeout 330s ssh -o BatchMode=yes -o ConnectTimeout=3 -o StrictHostKeyChecking=yes "$host" 'bash -se'
