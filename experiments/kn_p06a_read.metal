/* P0-6A real-weight memory-read reference. Every 16-byte vector is
 * consumed once; a small per-SIMD sum prevents dead-code elimination.
 * Logical read throughput, NOT a DRAM bandwidth counter. */
kernel void kn_p06a_read(
    constant uint &vectors, device const uint4 *weights, device uint *out,
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint4 a=uint4(0);
    uint start=group*2048u+tid;
    for(uint j=0;j<8;j++){
        uint i=start+j*256u;
        if(i<vectors)a+=weights[i];
    }
    uint sum=simd_sum(a.x+a.y+a.z+a.w);
    if(lane==0)out[group*8u+sg]=sum;
}
