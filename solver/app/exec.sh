if [ ! -x "$bin/$exe" ]; then
    echo "Missing $exe. Build with CUDSS_ROOT to enable all modes." >&2
    exit 2
fi
# Pipes/files keep the entire established stream. A human terminal shows
# only the observer unless the caller explicitly requests raw records.
if [ -t 1 ] && [ "${IHPR_SHOW_RECEIPTS:-0}" != 1 ]; then
    exec "$bin/launch" "$bin/$exe" "$@" >/dev/null
fi
exec "$bin/launch" "$bin/$exe" "$@"
