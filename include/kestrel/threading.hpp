#pragma once

namespace kestrel {

// Sets how many threads kestrel's parallel ops (currently matmul) may use for
// calls made from this thread. Throws std::invalid_argument if n < 1.
// Without OpenMP this does nothing: everything runs on one thread.
void set_num_threads(int n);

// The thread count parallel ops will use. Returns 1 without OpenMP.
int get_num_threads();

}  // namespace kestrel
