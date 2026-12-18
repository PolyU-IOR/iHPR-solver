// A very long group serializes a warp in the NT predictor. For groups
// beyond the short-loop budget, charge eight warp sweeps per coordinate
// against one pass over the operator. Projection tiling is independent.
inline bool bounded_predictor(const Data& a,bool sparse=false){
    uint64_t serial=0;
    int free=0,bounds=0,cones=0;
    for(auto g:a.groups){
        if(g.size>1024)return false;
        if(g.size>256)serial+=g.size;
        free+=g.kind==Free;
        bounds+=g.kind==Positive||g.kind==Negative;
        cones+=g.kind>=Lorentz;
    }
    // On free-heavy sparse systems a large scalar barrier block can
    // leave the interior trial ill conditioned. Continue HPR directly.
    if(sparse&&free>=a.size()-free&&bounds>cones)return false;
    return 8*32*serial<=a.edges.size();
}
