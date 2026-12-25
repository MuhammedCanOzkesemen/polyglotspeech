// Hands live sound from the thread that receives it to the thread that recognises it.
//
// One thread writes and one other thread reads. Neither ever waits: there is no lock, and memory is
// reserved only once. If the reader is too slow, new sound does not fit. It is then left out and
// counted, so that the caller can say so, instead of getting a text with a silent gap.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace polyglot {

class RingBuffer {
 public:
  explicit RingBuffer(std::size_t capacity) : samples_(capacity) {
    if (capacity == 0) throw std::invalid_argument("The capacity must be positive");
  }

  // Writer only. Returns how many samples fitted; the rest is lost.
  std::size_t write(std::span<const float> sound) noexcept {
    const std::uint64_t end = written_.load(std::memory_order_relaxed);
    // Acquire: the reader has finished with the samples that it gave back.
    const std::uint64_t start = read_.load(std::memory_order_acquire);
    const std::size_t free = samples_.size() - static_cast<std::size_t>(end - start);
    const std::size_t count = std::min(sound.size(), free);
    const std::size_t place = index(end);
    const std::size_t first = std::min(count, samples_.size() - place);
    std::copy_n(sound.data(), first, samples_.data() + place);
    std::copy_n(sound.data() + first, count - first, samples_.data());
    // Release: whoever sees the new end also sees the samples.
    written_.store(end + count, std::memory_order_release);
    if (count < sound.size()) lost_.fetch_add(sound.size() - count, std::memory_order_relaxed);
    return count;
  }

  // Reader only. Copies the oldest samples and keeps them, because blocks for the network overlap.
  // Returns false and copies nothing if there are not enough.
  bool peek(std::span<float> sound) const noexcept {
    if (sound.size() > available()) return false;
    const std::size_t place = index(read_.load(std::memory_order_relaxed));
    const std::size_t first = std::min(sound.size(), samples_.size() - place);
    std::copy_n(samples_.data() + place, first, sound.data());
    std::copy_n(samples_.data(), sound.size() - first, sound.data() + first);
    return true;
  }

  // Reader only. Gives back the oldest samples and returns how many there were.
  std::size_t skip(std::size_t count) noexcept {
    count = std::min(count, available());
    read_.store(read_.load(std::memory_order_relaxed) + count, std::memory_order_release);
    return count;
  }

  // Exact for the reader. For any other thread it may already be out of date.
  std::size_t available() const noexcept {
    const std::uint64_t start = read_.load(std::memory_order_relaxed);
    return static_cast<std::size_t>(written_.load(std::memory_order_acquire) - start);
  }

  std::size_t capacity() const noexcept { return samples_.size(); }
  std::uint64_t lost() const noexcept { return lost_.load(std::memory_order_relaxed); }

 private:
  std::size_t index(std::uint64_t position) const noexcept {
    return static_cast<std::size_t>(position % samples_.size());
  }

  static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

  std::vector<float> samples_;
  // Counted from the start and never set back: 64 bits last for millions of years of sound. Each on
  // its own cache line, so that the two threads do not slow each other down.
  alignas(64) std::atomic<std::uint64_t> written_{0};
  alignas(64) std::atomic<std::uint64_t> read_{0};
  alignas(64) std::atomic<std::uint64_t> lost_{0};
};

}  // namespace polyglot
