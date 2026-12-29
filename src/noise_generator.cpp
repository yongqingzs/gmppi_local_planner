// Copyright (c) 2022 Samsung Research America, @artofnothingness Alexey Budyakov
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "gmppi_local_planner/tools/noise_generator.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <xtensor/xmath.hpp>
#include <xtensor/xrandom.hpp>
#include <xtensor/xnoalias.hpp>

namespace gmppi_local_planner
{

void NoiseGenerator::initialize(
  gmppi_local_planner::models::OptimizerSettings & settings, bool is_holonomic,
  const std::string & name, ParametersHandler * param_handler)
{
  settings_ = settings;
  is_holonomic_ = is_holonomic;
  active_ = true;

  auto getParam = param_handler->getParamGetter(name);
  getParam(regenerate_noises_, "regenerate_noises", false);

  if (regenerate_noises_) {
    noise_thread_ = std::thread(std::bind(&NoiseGenerator::noiseThread, this));
  } else {
    generateNoisedControls();
  }
}

void NoiseGenerator::shutdown()
{
  {
    std::lock_guard<std::mutex> guard(noise_lock_);
    active_ = false;
  }
  noise_cond_.notify_all();
  if (noise_thread_.joinable()) {
    noise_thread_.join();
  }
}

void NoiseGenerator::generateNextNoises()
{
  // Trigger the thread to run in parallel to this iteration
  // to generate the next iteration's noises (if applicable).
  {
    std::unique_lock<std::mutex> guard(noise_lock_);
    ready_ = true;
  }
  noise_cond_.notify_all();
}

void NoiseGenerator::setNoisedControls(
  models::State & state,
  const models::ControlSequence & control_sequence)
{
  setNoisedControls(state, control_sequence, state.cvx.shape(0));
}

void NoiseGenerator::setNoisedControls(
  models::State & state,
  const models::ControlSequence & control_sequence,
  std::size_t row_count)
{
  std::unique_lock<std::mutex> guard(noise_lock_);

  const std::size_t rows = std::min(row_count, state.cvx.shape(0));
  const std::size_t cols = state.cvx.shape(1);
  if (rows == 0 || cols == 0) {
    return;
  }

  const float * __restrict__ seq_vx = control_sequence.vx.data();
  const float * __restrict__ seq_vy = control_sequence.vy.data();
  const float * __restrict__ seq_wz = control_sequence.wz.data();
  const float * __restrict__ noise_vx = noises_vx_.data();
  const float * __restrict__ noise_vy = noises_vy_.data();
  const float * __restrict__ noise_wz = noises_wz_.data();
  float * __restrict__ dst_vx = state.cvx.data();
  float * __restrict__ dst_vy = state.cvy.data();
  float * __restrict__ dst_wz = state.cwz.data();

  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t offset = r * cols;
    for (std::size_t t = 0; t < cols; ++t) {
      dst_vx[offset + t] = seq_vx[t] + noise_vx[offset + t];
      dst_vy[offset + t] = seq_vy[t] + noise_vy[offset + t];
      dst_wz[offset + t] = seq_wz[t] + noise_wz[offset + t];
    }
  }
}

void NoiseGenerator::reset(models::OptimizerSettings & settings, bool is_holonomic)
{
  std::lock_guard<std::mutex> guard(noise_lock_);
  settings_ = settings;
  is_holonomic_ = is_holonomic;
  xt::noalias(noises_vx_) = xt::zeros<float>({settings_.batch_size, settings_.time_steps});
  xt::noalias(noises_vy_) = xt::zeros<float>({settings_.batch_size, settings_.time_steps});
  xt::noalias(noises_wz_) = xt::zeros<float>({settings_.batch_size, settings_.time_steps});
  ready_ = false;
  generateNoisedControls();
}

void NoiseGenerator::updateSamplingStd(const models::SamplingStd & sampling_std)
{
  bool notify = false;
  {
    std::lock_guard<std::mutex> guard(noise_lock_);
    settings_.sampling_std = sampling_std;
    if (is_holonomic_ && sampling_std.vy <= 0.0f &&
      noises_vy_.shape(0) == settings_.batch_size &&
      noises_vy_.shape(1) == settings_.time_steps)
    {
      xt::noalias(noises_vy_) = xt::zeros<float>({settings_.batch_size, settings_.time_steps});
    }
    if (!regenerate_noises_) {
      generateNoisedControls();
    } else if (active_) {
      ready_ = true;
      notify = true;
    }
  }
  if (notify) {
    noise_cond_.notify_all();
  }
}

void NoiseGenerator::noiseThread()
{
  std::unique_lock<std::mutex> guard(noise_lock_);
  while (active_) {
    noise_cond_.wait(guard, [this]() {return ready_ || !active_;});
    if (!active_) {
      break;
    }
    ready_ = false;
    generateNoisedControls();
  }
}

void NoiseGenerator::generateNoisedControls()
{
  auto & s = settings_;

  xt::noalias(noises_vx_) = xt::random::randn<float>(
    {s.batch_size, s.time_steps}, 0.0f,
    s.sampling_std.vx);
  xt::noalias(noises_wz_) = xt::random::randn<float>(
    {s.batch_size, s.time_steps}, 0.0f,
    s.sampling_std.wz);
  if (is_holonomic_) {
    if (s.sampling_std.vy > 0.0f) {
      xt::noalias(noises_vy_) = xt::random::randn<float>(
        {s.batch_size, s.time_steps}, 0.0f, s.sampling_std.vy);
    } else {
      xt::noalias(noises_vy_) = xt::zeros<float>({s.batch_size, s.time_steps});
    }
  }
}

}  // namespace gmppi_local_planner
