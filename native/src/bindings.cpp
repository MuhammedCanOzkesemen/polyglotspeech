#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "polyglot/ring_buffer.hpp"

namespace py = pybind11;
using polyglot::RingBuffer;

namespace {

using Sound = py::array_t<float, py::array::c_style>;

std::span<const float> view(const Sound& sound) {
  if (sound.ndim() != 1) throw std::invalid_argument("Expected mono sound with one dimension");
  return {sound.data(), static_cast<std::size_t>(sound.size())};
}

}  // namespace

PYBIND11_MODULE(polyglot_native, module) {
  module.doc() = "Live sound before the speech model.";

  // The Python lock is kept: copying a block takes less than a microsecond, but a thread that gives
  // the lock away can wait milliseconds to get it back.
  py::class_<RingBuffer>(module, "RingBuffer")
      .def(py::init<std::size_t>(), py::arg("capacity"))
      .def(
          "write", [](RingBuffer& self, const Sound& sound) { return self.write(view(sound)); },
          py::arg("sound").noconvert())
      .def(
          "peek",
          [](const RingBuffer& self, std::size_t count) -> py::object {
            if (count > self.available()) return py::none();
            Sound sound(static_cast<py::ssize_t>(count));
            self.peek({sound.mutable_data(), count});
            return sound;
          },
          py::arg("count"))
      .def("skip", &RingBuffer::skip, py::arg("count"))
      .def_property_readonly("available", &RingBuffer::available)
      .def_property_readonly("capacity", &RingBuffer::capacity)
      .def_property_readonly("lost", &RingBuffer::lost);
}
