// Without a framework, so that the sanitizers see only our code.
#include "polyglot/ring_buffer.hpp"

#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <thread>

#define CHECK(condition)                                                    \
  do {                                                                      \
    if (!(condition)) {                                                     \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

namespace {

using polyglot::RingBuffer;

std::vector<float> numbers(std::size_t count, float first = 0) {
  std::vector<float> values(count);
  std::iota(values.begin(), values.end(), first);
  return values;
}

void wraps_around_and_keeps_the_order() {
  RingBuffer buffer(5);
  std::vector<float> out(3);
  float next = 0;
  for (int round = 0; round < 20; ++round) {
    CHECK(buffer.write(numbers(3, next)) == 3);
    CHECK(buffer.peek(out) && out == numbers(3, next));
    CHECK(buffer.skip(3) == 3);
    next += 3;
  }
  CHECK(buffer.available() == 0 && buffer.lost() == 0);
}

void counts_what_does_not_fit() {
  RingBuffer buffer(4);
  CHECK(buffer.write(numbers(6)) == 4);
  CHECK(buffer.write(numbers(1)) == 0);
  CHECK(buffer.lost() == 3);
  std::vector<float> out(4);
  CHECK(buffer.peek(out) && out == numbers(4));  // what was there first is not damaged
}

void refuses_what_cannot_work() {
  RingBuffer buffer(4);
  buffer.write(numbers(2));
  std::vector<float> out(3, -1.0F);
  CHECK(!buffer.peek(out) && out[0] == -1.0F);
  CHECK(buffer.skip(10) == 2);
  bool refused = false;
  try {
    RingBuffer nothing(0);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHECK(refused);
}

// The thread sanitizer proves here that no sample is read while it is written.
void two_threads_lose_nothing_and_mix_nothing_up() {
  constexpr std::size_t total = 1 << 20;  // floats count exactly up to 2^24
  RingBuffer buffer(1000);
  std::thread writer([&buffer] {
    std::size_t done = 0;
    while (done < total) {
      const auto block = numbers(std::min<std::size_t>(128, total - done), static_cast<float>(done));
      std::span<const float> rest(block);
      while (!rest.empty()) {
        const std::size_t room = buffer.capacity() - std::min(buffer.capacity(), buffer.available());
        const std::size_t written = buffer.write(rest.first(std::min(room, rest.size())));
        rest = rest.subspan(written);
        done += written;
        if (written == 0) std::this_thread::yield();
      }
    }
  });
  std::vector<float> out(300);
  std::size_t expected = 0;
  while (expected < total) {
    const std::size_t count = std::min(out.size(), total - expected);
    if (!buffer.peek(std::span(out).first(count))) {
      std::this_thread::yield();
      continue;
    }
    for (std::size_t i = 0; i < count; ++i) CHECK(out[i] == static_cast<float>(expected + i));
    const std::size_t advance = std::min<std::size_t>(200, count);  // blocks overlap
    CHECK(buffer.skip(advance) == advance);
    expected += advance;
  }
  writer.join();
  CHECK(buffer.lost() == 0);
}

}  // namespace

int main() {
  wraps_around_and_keeps_the_order();
  counts_what_does_not_fit();
  refuses_what_cannot_work();
  two_threads_lose_nothing_and_mix_nothing_up();
  std::puts("ring buffer: all tests passed");
}
