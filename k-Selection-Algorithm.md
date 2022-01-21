Alabi et al. analyzed 2012 different GPU algorithms for the *k*-Selection problem. Their [`BucketSelect`](https://dl.acm.org/doi/abs/10.1145/2133803.2345676) performed best, which is also implemented similarly in `thrustshift`. The implementation here restricts the histogram size to 256 bins and selects the *k* largest values based on their absolute values. The absolute value of the used value type must be a `float`, `double`,  `int`, `long int`, `unsigned`, or `long unsigned`.

```cpp
values = [1, 2, -3, -5, -10, 20, 21, 7]
k = 3
selected = k_select_abs(values, k)
// selected = [-10, 20, 21]
```

First, the values are put into a histogram with 256 bins based on the first 4 Byte of their absolute value, which is just cast into a number between [0, 255]. Second, a scan is calculated on the histogram from the highest to the lowest bin, such that each bin *i* contains the amount of values which are
located in bin *i* or in higher bins. If one bin *i* contains exactly *k* values, all values with an absolute value with a byte prefix of *i* or larger, are included in the selected values. If no bin contains exactly *k* values, then the first bin *j*, which contains more than *k* values denotes the byte prefix of the absolute values for which the histogram is calculated again. That can also be seen as a 'zoom' into bin *j*. Thus, all values of bin *j* are distributed again among 256 bins based on their **next** `[4,8)` first bits. If a bin with exactly the remaining amount of values is found, the selection can start based on a 8 byte prefix. Otherwise the next histogram is calculated until all bits of the absolute type are checked.

The implementation consists out of three major parts: the histogram calculation, the scan of the histogram, and the selection of values based on the byte prefix. First, we compare the performance of the histogram implementation. We create `2**20` uniformly distributed random `float` numbers between `[-1e+7,1e+7]` and set `k=36`. Thus, the four histograms are significantly different. However, for our implementations the runtimes do not significantly differ between the four histograms, and thus it is sufficient to analyze the mean runtime calculated out of the four histograms.

Our implementation of `bin_values256` outputs one histogram for each CUDA block. Afterwards, one single block is used to sum the histograms into one single histogram. Due to occupancy effects, the grid dimension of `bin_values256` should be a multiple of the number of SMs. The GPU used here is the GeForce RTX 2080 Ti and has 68 SMs. We call this parameter `num_histograms`. Another tuning parameter is the number of histograms which are kept simultaneously in shared memory (`num_sh_histograms`) and the block dimension (`block_dim`). Since one warp only works on one histogram in shared memory, more histograms in shared memory lower the contention of atomic incrementations. We call this implementation `bin_values + sum`.

Another way to implement the histogram is a threadfence technique, which determines the last block dynamically and uses the last block to sum all `num_histograms`. In that way an additional kernel launch to sum the histograms can be avoided. We call this scheme `threadfence`. Note that the
ticket counters are two integers, which must be set to zero before the threadfence kernel is executed.

Similar to the `threadfence` scheme, an additional kernel launch to sum the histograms can be avoided, if the final value for each bin is written
atomically to global memory by each block. This requires a zero initialization of the final histogram, which is included in the benchmarks. The parameter `num_histograms` is for this scheme just equal to the grid dimension. We call this scheme `atomic`.

For further comparison we show the performance of CUB's histogram device primitive. We call this scheme `cub`.

[[/k-selection-algorithm-figures/bin-values-time-averaged.png]]

The timings were measures with NVIDIA nsight compute profiler. As expected, the schemes with the last block calculating the summation of the histograms increase in time for large values of `num_histograms`. The tuning parameter `num_sh_histograms` does not affect performance and for further benchmarks we choose `num_sh_histograms = 1`.

Various combinations are possible to find the byte prefix and launching the next histogram calculation. The scan can be calculated on the device and we copy the `prefix` and the `bit_offset` values to the host and launch the next histogram calculation. The scan can also be calculated on the host by accessing the histogram values directly, which are saved in a unified memory buffer. We can also instruct everything from the device and launch the histogram calculation with dynamic parallelism. In that way one single block calculates the scan of the histogram and launches the next histogram calculation if necessary. However, just launching the kernel four times from the host and writing the `prefix` and `bit_offset` to global GPU memory is the best performing variant.
 
TODO: compare with a pure CPU implementation, which uses an ordered set.  
TODO: evaluate 8-pass idea for on-chip k-selection implementation.  
TODO: evaluate stronger shared memory histogram privatization to single GPU threads.  
