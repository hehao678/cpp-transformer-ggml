# cpp-transformer-ggml

A lightweight Transformer inference engine implemented in C++ with ggml library, focusing on efficiency and deployability.


## Environment Requirements
- CMake 3.16+
- GCC 9.4+ (support C++17)
- ggml library (submodule included)
- Optional: CLBlast (for GPU acceleration)

```
conda create -n cpp_transformer python=3.10  -y
conda activate cpp_transformer 
cd python_prototype && pip install -r requirements
```