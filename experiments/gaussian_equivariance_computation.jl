## Synthetic experiment: evaluate computation time
## -----------------------------------------------

Random.seed!(seed)

N = 1001  # First simulation will be discarded
n = 100

# Use "correct" rotation representative inversion (rep_inv_rotate)
# or one that does not sample from the stabilizer subgroup (rep_inv_rotate_det)
f_rep_inv = ARG_det ? rep_inv_rotate_det : rep_inv_rotate

# Create group object
G = Group(f_transform=rotate_d, f_inv_transform=inv_rotate_d, f_transform_Y=rotate_d, f_inv_transform_Y=inv_rotate_d,
          f_max_inv=max_inv_rotate, f_rep_inv=f_rep_inv)

# Create resampler object
RS = EquivariantResampler(ARG_B, G)

# Initialize tests
tests = [
    FUSE(GV_RN_FS, CR(G,RS))
    SK(GV_RN_SK, CR(G,RS))
]

# Initialize data sampling function
Σx = fill(0.75, ARG_d, ARG_d)
inds_diag = diagind(Σx)
Σx[inds_diag] .= 1
Px = MvNormal(zeros(ARG_d), Σx)
function sample_data(data::Data, Px::Distribution)
    P = Normal(0, 1)
    rand!(P, data.y)
    rand!(Px, data.x)
    data.y += data.x
end
f_sample_data = data -> sample_data(data,Px)

# Run experiment
det = ARG_det ? "_det" : "_rand"
reuse = ARG_reuse ? "_reuse" : "_indep"
output_name = dir_out * "gauss_comp$(reuse)$(det)_SO$(ARG_d)_N$(N)_B$(ARG_B)_n$(n)"
output_file = open(output_name*".txt", "w")
results = []
if ARG_reuse
    push!(results, run_tests(output_file, "reuse", tests, f_sample_data=f_sample_data, N=N, n=n, dx=ARG_d, dy=ARG_d, seed=seed, same_ref=true))
else
    push!(results, run_tests(output_file, "indep", tests, f_sample_data=f_sample_data, N=N, n=n, dx=ARG_d, dy=ARG_d, seed=seed))
end
df = hcat(results...)
CSV.write(output_name*".csv", df)
close(output_file)