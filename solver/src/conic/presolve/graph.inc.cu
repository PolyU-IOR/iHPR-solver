struct Graph {
    std::vector<int> ptr,col,group,source;
    std::vector<double> val;
    Graph(const Data& a,const std::vector<int>* map=nullptr,bool device=false):group(a.size()){
        for(int k=0;k<int(a.groups.size());k++){
            auto b=a.groups[k];std::fill_n(group.begin()+b.start,b.size,k);
        }
        if(device)return;
        ptr.resize(a.size()+1);col.resize(2*a.edges.size());val.resize(col.size());
        if(map)source.resize(col.size());
        for(auto e:a.edges){++ptr[e.row+1];if(e.row!=e.col)++ptr[e.col+1];}
        std::partial_sum(ptr.begin(),ptr.end(),ptr.begin());
        col.resize(ptr.back());val.resize(ptr.back());
        if(map)source.resize(ptr.back());
        std::vector<int> next=ptr;
        int k=0;
        for(auto e:a.edges){
            int i=next[e.row]++,j=e.row==e.col?i:next[e.col]++;
            col[i]=e.col;val[i]=e.value;
            col[j]=e.row;val[j]=e.value;
            if(map)source[i]=source[j]=(*map)[k++];
        }
    }
};
constexpr int large_row=256;
