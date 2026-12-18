// Compare the current shadow residual with that at half the work.
// Only a continuation flag is copied to the host.
__global__ void forecast(const Grade *g,double *last,double tol,int *keep,bool far){
    double r=g->lifted.stop;
    *keep=g->valid&&isfinite(r)&&*last>r&&
          ((r<.4*(*last)&&(!far||r<sqrt(tol)))||r<10*tol);
    *last=r;
}
