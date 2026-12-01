struct CorrectionContext {
    StructuredBuffer<float> inv_masses;
    StructuredBuffer<float3> positions_in;
}

float3 calculate_correction(int i, int j, float rest_length, CorrectionContext c) {
    float3 xi = c.positions_in[i];
    float3 xj = c.positions_in[j];
    
    float wi = c.inv_masses[i];
    float wj = c.inv_masses[j];
    
    float3 correction = 0;
    float3 delta = xj - xi;
    float len = length(delta);
    float w = wi + wj;

    if (w > 0 && len > 1e-8) {
        correction = (wi / w) * (len - rest_length) * (delta / len);
    }
    return correction;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         // The CSR matrix data structure
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         // Rest lengthes of the neighbor edges
                         StructuredBuffer<float> neighbor_rest,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.4. Your code below.
    uint n;
    uint _;
    
}
