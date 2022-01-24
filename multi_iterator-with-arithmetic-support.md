

```cpp
#include <thrustshift/arithmetic-multi-iterator-reference.h>
#include <thrustshift/multi-iterator.h>

using namespace thrustshift;

constexpr int NR = 4;
using Ref = arithmetic_multi_iterator_reference<float&, NR>;
using It = multi_iterator<float*, NR, Ref>;

__global__ void f(It in, It out) { out[threadIdx.x] = in[threadIdx.x]; }
int main() {}
```