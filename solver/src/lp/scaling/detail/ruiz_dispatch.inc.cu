// Included by scaling.cu at namespace scope. Owns metadata only, never CSR data.
namespace hprlp {
RuizMatrixScaling::RuizMatrixScaling(const sparseMatrix* matrix):matrix_(matrix) {
    if(matrix_->row<=0 || matrix_->numElements<=kRuizLongRowThreshold) return;
    int* count=nullptr;
    auto cleanup=make_scope_exit([&](){
        if(count) cudaFree(count);
        if(long_rows_) {cudaFree(long_rows_);long_rows_=nullptr;}
    });
    CUDA_CHECK(hprlp_device_malloc_capacity(&count,sizeof(int)));
    CUDA_CHECK(cudaMemset(count,0,sizeof(int)));
    ruiz_find_long_rows(matrix_,nullptr,count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&long_count_,count,sizeof(int),cudaMemcpyDeviceToHost));
    if(long_count_>0) {
        CUDA_CHECK(hprlp_device_malloc_capacity(&long_rows_,std::size_t(long_count_)*sizeof(int)));
        CUDA_CHECK(cudaMemset(count,0,sizeof(int)));
        ruiz_find_long_rows(matrix_,long_rows_,count);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaFree(count));count=nullptr;
    cleanup.release();
}
RuizMatrixScaling::~RuizMatrixScaling() noexcept {
    if(long_rows_) cudaFree(long_rows_);
}
void RuizMatrixScaling::max_norm(HPRLP_FLOAT* result) const {
    if(matrix_->row<=0) return;
    if(long_count_) ruiz_long_row_max_norm(matrix_,long_rows_,long_count_,result);
    else CSR_A_row_norm(matrix_,result,99);
}
void RuizMatrixScaling::divide_rows(HPRLP_FLOAT* scale) const {
    if(matrix_->numElements<=0) return;
    if(long_count_) ruiz_long_row_divide(matrix_,long_rows_,long_count_,scale);
    else mul_CSR_A_row(const_cast<sparseMatrix*>(matrix_),scale,true);
}
void RuizMatrixScaling::divide_columns(HPRLP_FLOAT* scale) const {
    ruiz_column_divide(matrix_,scale);
}
}
