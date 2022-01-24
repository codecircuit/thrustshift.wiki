Loop unrolling is essential for performance of GPU kernels. Therefore, the following is a common pattern for a compile-time constant `M`:

```cpp
__global__ void f(It it, It other_it, float scalar) {
#pragma unroll
  for (int i = 0; i < M; ++i) {
    it[i * N + threadIdx.x] = scalar * it[i * N + threadIdx.x] + other_it[i * N  + threadIdx.x];
  }
}
```

This pattern occurs often if an operation is executed for multiple inputs, which are treated equally. Writing the for-loop explicitly bloats the code size and decreases the readability of the kernel. Thrustshift's `multi_iterator` provides a nice abstraction for these pattern:

```cpp
#include <thrustshift/arithmetic-multi-iterator-reference.h>
#include <thrustshift/multi-iterator.h>

using namespace thrustshift;

constexpr int M = 4;
using Ref = arithmetic_multi_iterator_reference<float&, M>;
using It = multi_iterator<float*, M, Ref>;

__global__ void f(It it, It other_it, float scalar) {
  it[threadIdx.x] = scalar * it[threadIdx.x] + other_it[threadIdx.x];
}
int main() {}
```

Also note that the loop unrolling can be seen in the PTX code with `cudaobjdump -ptx name_of_executable`. Here is an excerpt:

```
...
add.s64 %rd18, %rd5, %rd17;
add.s64 %rd19, %rd6, %rd17;
add.s64 %rd20, %rd7, %rd17;
add.s64 %rd21, %rd8, %rd17;
ld.global.f32 %f2, [%rd18];
ld.global.f32 %f3, [%rd19];
ld.global.f32 %f4, [%rd20];
ld.global.f32 %f5, [%rd21];
add.s64 %rd22, %rd13, %rd17;
add.s64 %rd23, %rd14, %rd17;
add.s64 %rd24, %rd15, %rd17;
add.s64 %rd25, %rd16, %rd17;
ld.global.f32 %f6, [%rd22];
ld.global.f32 %f7, [%rd23];
ld.global.f32 %f8, [%rd24];
ld.global.f32 %f9, [%rd25];
fma.rn.f32 %f10, %f2, %f1, %f6;
fma.rn.f32 %f11, %f3, %f1, %f7;
fma.rn.f32 %f12, %f4, %f1, %f8;
fma.rn.f32 %f13, %f5, %f1, %f9;
st.global.f32 [%rd18], %f10;
st.global.f32 [%rd19], %f11;
st.global.f32 [%rd20], %f12;
st.global.f32 [%rd21], %f13;
...
```