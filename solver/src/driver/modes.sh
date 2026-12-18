if [ "$#" -le 2 ]; then
    file=$1
    shift
    case "$file" in
      *.[mM][pP][sS]) mode=gpu-auto-lp; if [ ! -x "$bin/solve_gpu_lp" ]; then mode=gpu; fi ;;
      *.[cC][bB][fF]) mode=hpr ;;
      *) usage >&2; exit 2 ;;
    esac
    set -- "$mode" "$file" 1e-6 1000 2147483647 "$@"
fi
case "$1" in
  gpu-lp|gpu-lp-extended|gpu-auto-lp|gpu-prefix) exe=solve_gpu_lp ;;
  gpu|gpu-*) exe=solve_gpu ;;
  hpr|hpr-pure|matrix-free) exe=solve_cone ;;
  *) usage >&2; exit 2 ;;
esac
