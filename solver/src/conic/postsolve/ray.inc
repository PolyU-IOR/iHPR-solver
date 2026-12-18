void Search::recover(std::vector<double>& d){
    release();
    for(int j:heads)d[j]+=inset;
}

