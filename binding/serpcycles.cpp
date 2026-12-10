/* serpcycles: a Python binding that drives a Cycles interactive session.
 *
 * Python builds the scene (materials, meshes from numpy, an HDRI or a plain
 * colour world, camera), then starts the session and polls frame() for the
 * latest progressive image. Cycles renders on its own threads; a display
 * driver catches each update and turns it into 8-bit sRGB with straight
 * alpha for the caller.
 *
 * SPDX-FileCopyrightText: 2026 Chisomo Banzi
 * SPDX-License-Identifier: Apache-2.0 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <vector>

#include "device/device.h"
#include "integrator/denoiser.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "session/buffers.h"
#include "session/display_driver.h"
#include "session/session.h"
#include "util/half.h"
#include "util/log.h"
#include "util/path.h"
#include "util/tbb.h"
#include "util/transform.h"

namespace py = pybind11;
using namespace ccl;

static double now_ms()
{
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

/* ------------------------------------------------------------------------
 * View transforms: scene-linear Rec.709 (exposure applied) to 8-bit sRGB.
 */

enum ViewTransform { VIEW_STANDARD = 0, VIEW_AGX = 1 };

static inline float srgb_oetf(const float v)
{
  return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(::fmaxf(v, 0.0f), 1.0f / 2.4f) - 0.055f;
}

/* The sRGB OETF and 8-bit quantization: the arithmetic the binding has always
 * used, so "standard" output stays bit-identical. */
static inline uint8_t srgb8(const float v)
{
  return uint8_t(::fminf(::fmaxf(srgb_oetf(v), 0.0f), 1.0f) * 255.0f + 0.5f);
}

/* AgX (Troy Sobotka), Blender's default look since 4.0, in Benjamin
 * Wrensch's minimal approximation: inset matrix, log2 encoding, a 6th-order
 * fit of the contrast sigmoid, outset matrix. The matrices are the GLSL
 * (column-major) ones written as C rows. */
static const double agx_inset_ref[3][3] = {
    {0.842479062253094, 0.0784335999999992, 0.0792237451477643},
    {0.0423282422610123, 0.878468636469772, 0.0791661274605434},
    {0.0423756549057051, 0.0784336, 0.879142973793104}};
static const double agx_outset_ref[3][3] = {
    {1.19687900512017, -0.0980208811401368, -0.0990297440797205},
    {-0.0528968517574562, 1.15190312990417, -0.0989611768448433},
    {-0.0529716355144438, -0.0980434501171241, 1.15107367264116}};
static const float agx_min_ev = -12.47393f;
static const float agx_max_ev = 4.026069f;

/* The reference rows sum to 1 only within 1.4e-4, enough to tint some greys
 * by one 8-bit level. Scaled to sum to 1 and applied as
 * v_i + sum_j m_ij (v_j - v_i), a grey stays exactly grey in float too. */
struct NeutralMatrix {
  float m[3][3];
  explicit NeutralMatrix(const double ref[3][3])
  {
    for (int i = 0; i < 3; i++) {
      const double sum = ref[i][0] + ref[i][1] + ref[i][2];
      for (int j = 0; j < 3; j++) {
        m[i][j] = float(ref[i][j] / sum);
      }
    }
  }
  void apply(const float in[3], float out[3]) const
  {
    for (int i = 0; i < 3; i++) {
      float v = in[i];
      for (int j = 0; j < 3; j++) {
        if (j != i) {
          v += m[i][j] * (in[j] - in[i]);
        }
      }
      out[i] = v;
    }
  }
};
static const NeutralMatrix agx_inset(agx_inset_ref);
static const NeutralMatrix agx_outset(agx_outset_ref);

static inline float agx_contrast(const float x)
{
  const float x2 = x * x;
  const float x4 = x2 * x2;
  return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 +
         0.1191f * x - 0.00232f;
}

/* Scene-linear to AgX's display encoding, before its 2.2 EOTF. */
static inline void agx_encode(const float in[3], float out[3])
{
  float v[3], s[3];
  agx_inset.apply(in, v);
  for (int i = 0; i < 3; i++) {
    /* log2 of zero or less is undefined; anything that dark is black anyway. */
    const float ev = ::fminf(::fmaxf(log2f(::fmaxf(v[i], 1e-10f)), agx_min_ev), agx_max_ev);
    s[i] = agx_contrast((ev - agx_min_ev) / (agx_max_ev - agx_min_ev));
  }
  agx_outset.apply(s, out);
}

/* AgX's 2.2 EOTF, the sRGB OETF and 8-bit quantization, tabulated over the
 * encoded [0, 1]: those two powf per channel would be most of the per-pixel
 * cost. 4096 steps add under 0.04 of an 8-bit step to the rounding. */
struct AgxLut {
  static constexpr int N = 4096;
  uint8_t v[N + 1];
  AgxLut()
  {
    for (int i = 0; i <= N; i++) {
      v[i] = srgb8(powf(float(i) / float(N), 2.2f));
    }
  }
  uint8_t operator()(const float x) const
  {
    return v[int(::fminf(::fmaxf(x, 0.0f), 1.0f) * float(N) + 0.5f)];
  }
};
static const AgxLut agx_lut;

/* One premultiplied scene-linear pixel to 8-bit display RGBA with straight
 * alpha. Colour is un-premultiplied before the view transform, since tone
 * mapping does not commute with the alpha multiply. */
static inline void convert_pixel(
    float r, float g, float b, const float a, const float exposure, const int view, uint8_t *out)
{
  if (a > 0.0f && a < 1.0f) {
    const float inv = 1.0f / a;
    r *= inv;
    g *= inv;
    b *= inv;
  }
  if (view == VIEW_AGX) {
    const float in[3] = {r * exposure, g * exposure, b * exposure};
    float enc[3];
    agx_encode(in, enc);
    out[0] = agx_lut(enc[0]);
    out[1] = agx_lut(enc[1]);
    out[2] = agx_lut(enc[2]);
  }
  else {
    out[0] = srgb8(r * exposure);
    out[1] = srgb8(g * exposure);
    out[2] = srgb8(b * exposure);
  }
  out[3] = uint8_t(::fminf(::fmaxf(a, 0.0f), 1.0f) * 255.0f + 0.5f);
}

/* ------------------------------------------------------------------------
 * Display driver.
 */

/* Catches progressive updates; converts the premultiplied linear half floats
 * to 8-bit sRGB with straight alpha. */
class FrameDriver : public DisplayDriver {
 public:
  void next_tile_begin() override {}

  bool update_begin(const Params &params, const int width, const int height) override
  {
    lock_ = std::unique_lock<std::mutex>(mutex_);
    const size_t need = size_t(params.size.x) * size_t(params.size.y);
    if (half_.size() < need) {
      half_.resize(need);
    }
    w_ = width;
    h_ = height;
    return true;
  }

  void update_end() override
  {
    have_half_ = true;
    /* Read here, on Cycles' thread, so the count belongs to this image. */
    frame_samples_ = samples_in_buffer ? samples_in_buffer() : 0;
    convert_locked();
    lock_.unlock();
  }

  half4 *map_texture_buffer() override
  {
    return half_.data();
  }
  void unmap_texture_buffer() override {}

  void zero() override
  {
    std::lock_guard<std::mutex> guard(mutex_);
    std::fill(half_.begin(), half_.end(), half4());
    have_half_ = false;
  }

  void draw(const Params & /*params*/) override {}

  /* Convert the last update again, so an exposure or view transform change
   * shows on a finished render too. */
  void reconvert()
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (have_half_ && frame_id_ > 0) {
      convert_locked();
    }
  }

  /* The latest frame into a new numpy array: (id, samples, time_ms, rgba[h, w, 4]). */
  bool latest(int &id, int &samples, double &t, py::object &out)
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (frame_id_ == 0) {
      return false;
    }
    py::array_t<uint8_t> a({frame_h_, frame_w_, 4});
    std::memcpy(a.mutable_data(), rgba_.data(), rgba_.size());
    id = frame_id_;
    samples = frame_samples_;
    t = frame_time_;
    out = std::move(a);
    return true;
  }

  std::atomic<float> exposure{1.0f};
  std::atomic<int> view{VIEW_STANDARD};
  std::atomic<double> last_convert_ms{0.0};
  /* Samples in Cycles' render buffer; called on Cycles' thread only. */
  std::function<int()> samples_in_buffer;

 private:
  void convert_locked()
  {
    const double t0 = now_ms();
    const int w = w_, h = h_;
    const float ex = exposure.load();
    const int vt = view.load();
    rgba_.resize(size_t(w) * size_t(h) * 4);
    const half4 *src = half_.data();
    uint8_t *dst = rgba_.data();
    /* Rows in parallel: this runs on Cycles' thread between samples, and at
     * full HD one thread spends tens of ms in powf. Isolated, so a thread
     * waiting here while holding mutex_ never picks up someone else's task.
     * Cycles fills the buffer bottom row first (OpenGL's way); images want
     * the top row first. */
    isolate_task([&] {
      parallel_for(blocked_range<int>(0, h), [&](const blocked_range<int> &rows) {
        for (int y = rows.begin(); y < rows.end(); y++) {
          const half4 *row = src + size_t(h - 1 - y) * size_t(w);
          uint8_t *out = dst + size_t(y) * size_t(w) * 4;
          for (int x = 0; x < w; x++, out += 4) {
            const half4 &p = row[x];
            convert_pixel(half_to_float(p.x),
                          half_to_float(p.y),
                          half_to_float(p.z),
                          half_to_float(p.w),
                          ex,
                          vt,
                          out);
          }
        }
      });
    });
    frame_w_ = w;
    frame_h_ = h;
    frame_id_++;
    frame_time_ = now_ms();
    last_convert_ms = frame_time_ - t0;
  }

  std::mutex mutex_;
  std::unique_lock<std::mutex> lock_;
  std::vector<half4> half_;
  std::vector<uint8_t> rgba_;
  bool have_half_ = false;
  int w_ = 0, h_ = 0, frame_w_ = 0, frame_h_ = 0;
  int frame_id_ = 0;
  int frame_samples_ = 0;
  double frame_time_ = 0.0;
};

/* ------------------------------------------------------------------------
 * Renderer.
 */

/* Session keeps the state that says a render is over protected; this
 * subclass reads it. */
class SerpSession : public Session {
 public:
  using Session::Session;

  bool reset_pending()
  {
    const thread_scoped_lock lock(delayed_reset_.mutex);
    return delayed_reset_.do_reset;
  }

  /* Samples in the render buffer. Only safe on the session thread, which
   * owns the scheduler. */
  int samples_in_buffer() const
  {
    return render_scheduler_.get_num_rendered_samples();
  }

  /* Call with the scene mutex held. True once the latest render has handed
   * its last frame (denoised, when on) to the display driver and the
   * session sits idle; `samples` is then its sample count. The session
   * thread applies a reset (which zeroes the finished-tile count) and asks
   * the scheduler for work under the scene mutex, so neither can be half
   * done here. The tile count, not the sample count, says "over": a render
   * that adaptive sampling stops early never reaches n, and Cycles' last
   * denoise-only pass sets the progress sample count to 0. */
  bool finished(int &samples)
  {
    const thread_scoped_lock reset_lock(delayed_reset_.mutex);
    const thread_scoped_lock pause_lock(pause_mutex_);
    if (delayed_reset_.do_reset || new_work_added_ || progress.get_rendered_tiles() < 1) {
      return false;
    }
    string status, substatus;
    progress.get_status(status, substatus);
    if (status != "Rendering Done") {
      return false;
    }
    samples = render_scheduler_.get_num_rendered_samples();
    return true;
  }
};

/* Three numbers from a tuple, list or numpy array. */
static float3 seq3(const py::sequence &s)
{
  if (py::len(s) < 3) {
    throw py::value_error("expected three numbers");
  }
  return make_float3(s[0].cast<float>(), s[1].cast<float>(), s[2].cast<float>());
}

/* The Principled BSDF every material is. Cycles 5.2 has no dispersion socket
 * on it (or on the Glass BSDF), so that value is accepted and ignored. */
static unique_ptr<ShaderGraph> principled_graph(const float3 color,
                                                const float metallic,
                                                const float roughness,
                                                const float transmission,
                                                const float ior,
                                                const float coat)
{
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
  bsdf->set_base_color(color);
  bsdf->set_metallic(metallic);
  bsdf->set_roughness(roughness);
  bsdf->set_transmission_weight(transmission);
  bsdf->set_ior(ior);
  bsdf->set_coat_weight(coat);
  graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
  return graph;
}

class Renderer {
 public:
  Renderer(const std::string &device, int width, int height) : width_(width), height_(height)
  {
    DeviceType type = Device::type_from_string(device.c_str());
    vector<DeviceInfo> devices = Device::available_devices(DEVICE_MASK(type));
    if (devices.empty()) {
      devices = Device::available_devices(DEVICE_MASK_CPU);
    }
    session_params_.device = devices.front();
    /* Left at its default the denoise device is the CPU, and the OptiX
     * denoiser silently falls back to OIDN on the CPU. */
    session_params_.denoise_device = session_params_.device;
    session_params_.background = false;
    session_params_.headless = false;
    session_params_.samples = 1024;
    session_params_.threads = 0;
    session_params_.use_auto_tile = false;
    session_params_.use_resolution_divider = true;
    session_params_.shadingsystem = SHADINGSYSTEM_SVM;

    scene_params_.shadingsystem = SHADINGSYSTEM_SVM;
    scene_params_.bvh_type = BVH_TYPE_DYNAMIC;
    scene_params_.background = false;

    session_ = make_unique<SerpSession>(session_params_, scene_params_);
    auto driver = make_unique<FrameDriver>();
    driver_ = driver.get();
    /* The session ends its thread, and with it the driver, before it dies. */
    driver->samples_in_buffer = [s = session_.get()] { return s->samples_in_buffer(); };
    session_->set_display_driver(std::move(driver));

    Scene *scene = session_->scene.get();
    thread_scoped_lock lock(scene->mutex);
    Pass *pass = scene->create_node<Pass>();
    pass->set_name(ustring("combined"));
    pass->set_type(PASS_COMBINED);
    /* No separate shadow catcher pass, so the combined pass carries caught
     * shadows: in its alpha over a transparent film, over the world when
     * opaque. Blender does the same when that pass is off. */
    scene->film->set_use_approximate_shadow_catcher(true);
    scene->camera->set_full_width(width_);
    scene->camera->set_full_height(height_);
    scene->camera->set_nearclip(0.01f);
    scene->camera->set_farclip(1e7f);
    scene->camera->compute_auto_viewplane();
  }

  ~Renderer()
  {
    close();
  }

  std::string device_name() const
  {
    return session_params_.device.description;
  }

  /* Cycles' own automatic choice: OpenImageDenoise on the GPU where it runs
   * (RTX cards do), else OptiX, else OIDN on the CPU. OptiX denoises several
   * times faster but leaves the bottom row of the image dark with driver
   * 615 (Blender 5.3 does it too). SERPCYCLES_DENOISER=optix, oidn or
   * oidn-cpu overrides the choice, for comparisons. */
  void set_denoise(bool on, int start_sample)
  {
    check_open();
    DenoiserType type = Denoiser::automatic_viewport_denoiser_type(session_params_.denoise_device);
    bool use_gpu = true;
    if (const char *env = getenv("SERPCYCLES_DENOISER")) {
      const std::string s(env);
      type = s == "optix" ? DENOISER_OPTIX : DENOISER_OPENIMAGEDENOISE;
      use_gpu = s != "oidn-cpu";
    }
    edit_scene([&](Scene *scene) {
      Integrator *integrator = scene->integrator;
      integrator->set_use_denoise(on);
      integrator->set_denoise_start_sample(start_sample);
      integrator->set_denoiser_type(type);
      integrator->set_denoise_use_gpu(use_gpu);
      return true;
    });
  }

  /* Adaptive sampling stops converged pixels early, but checks convergence
   * between batches of samples, so a live view refines in coarser steps
   * (about 350 ms apart against 75 ms without it, OptiX, 960x540). Blender
   * turns it off for the viewport and on for final renders by default;
   * Cycles' own default is on. */
  void set_adaptive_sampling(bool on)
  {
    edit_scene([&](Scene *scene) {
      Integrator *integrator = scene->integrator;
      if (integrator->get_use_adaptive_sampling() == on) {
        return false;
      }
      integrator->set_use_adaptive_sampling(on);
      return true;
    });
  }

  int add_material(py::sequence color,
                   float metallic,
                   float roughness,
                   float transmission,
                   float ior,
                   float /*dispersion*/,
                   float coat)
  {
    check_open();
    const float3 c = seq3(color);
    Scene *scene = session_->scene.get();
    py::gil_scoped_release release;
    thread_scoped_lock lock(scene->mutex);
    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(principled_graph(c, metallic, roughness, transmission, ior, coat));
    shader->tag_update(scene);
    shaders_.push_back(shader);
    /* Not used by anything yet, so no reset. */
    return int(shaders_.size()) - 1;
  }

  /* Rebuild a material's graph in place: every object using it follows. */
  void set_material(int index,
                    py::sequence color,
                    float metallic,
                    float roughness,
                    float transmission,
                    float ior,
                    float /*dispersion*/,
                    float coat)
  {
    check_open();
    Shader *shader = shader_at(index);
    const float3 c = seq3(color);
    edit_scene([&](Scene *scene) {
      shader->set_graph(principled_graph(c, metallic, roughness, transmission, ior, coat));
      shader->tag_update(scene);
      return true;
    });
  }

  int add_mesh(py::array_t<float, py::array::c_style | py::array::forcecast> vertices,
               py::array_t<int, py::array::c_style | py::array::forcecast> triangles,
               int material,
               bool smooth,
               bool shadow_catcher)
  {
    check_open();
    if (vertices.ndim() != 2 || vertices.shape(1) != 3 || triangles.ndim() != 2 ||
        triangles.shape(1) != 3)
    {
      throw py::value_error("vertices and triangles must be (n, 3) arrays");
    }
    Shader *shader = shader_at(material);
    const auto v = vertices.unchecked<2>();
    const auto t = triangles.unchecked<2>();
    int index = 0;
    edit_scene([&](Scene *scene) {
      Mesh *mesh = scene->create_node<Mesh>();
      /* v5.2 keeps positions as an attribute, written in place after a resize. */
      mesh->resize_mesh(int(v.shape(0)), int(t.shape(0)));
      packed_float3 *P = mesh->get_position_for_write();
      for (ssize_t i = 0; i < v.shape(0); i++) {
        P[i] = make_float3(v(i, 0), v(i, 1), v(i, 2));
      }
      int *tris = mesh->get_triangles().data();
      for (ssize_t i = 0; i < t.shape(0); i++) {
        tris[i * 3 + 0] = t(i, 0);
        tris[i * 3 + 1] = t(i, 1);
        tris[i * 3 + 2] = t(i, 2);
      }
      std::ranges::fill(mesh->get_smooth(), smooth);
      std::ranges::fill(mesh->get_shader(), 0);
      mesh->tag_triangles_modified();
      mesh->tag_shader_modified();
      mesh->tag_smooth_modified();
      /* A material nothing used yet may have been compiled empty already. */
      shader->tag_used(scene);
      array<Node *> used;
      used.push_back_slow(shader);
      mesh->set_used_shaders(used);

      Object *object = scene->create_node<Object>();
      object->set_geometry(mesh);
      object->set_tfm(transform_identity());
      object->set_is_shadow_catcher(shadow_catcher);
      /* Flags the scene's shadow catcher state as stale too. */
      object->tag_update(scene);
      objects_.push_back({object, mesh});
      index = int(objects_.size()) - 1;
      return true;
    });
    return index;
  }

  /* World-from-object, row-major 4x4. Only the top-level BVH changes: with
   * BVH_TYPE_DYNAMIC the mesh's own BVH and data stay on the device. */
  void set_object_transform(int index,
                            py::array_t<float, py::array::c_style | py::array::forcecast> matrix)
  {
    check_open();
    if (matrix.ndim() != 2 || matrix.shape(0) != 4 || matrix.shape(1) != 4) {
      throw py::value_error("matrix must be 4x4");
    }
    Object *object = object_at(index).object;
    const auto m = matrix.unchecked<2>();
    const Transform tfm = make_transform(m(0, 0), m(0, 1), m(0, 2), m(0, 3),
                                         m(1, 0), m(1, 1), m(1, 2), m(1, 3),
                                         m(2, 0), m(2, 1), m(2, 2), m(2, 3));
    edit_scene([&](Scene *scene) {
      /* A drag sends repeats; skip them rather than restart sampling. */
      if (object->tfm_equals(tfm)) {
        return false;
      }
      object->set_tfm(tfm);
      object->tag_update(scene);
      return true;
    });
  }

  void set_object_material(int index, int material)
  {
    check_open();
    ObjectSlot slot = object_at(index);
    Shader *shader = shader_at(material);
    edit_scene([&](Scene *scene) {
      Mesh *mesh = slot.mesh;
      if (mesh->get_used_shaders().size() == 1 && mesh->get_used_shaders()[0] == shader) {
        return false;
      }
      /* An unused shader was compiled empty; tag it before the mesh takes
       * a reference, or it stays that way. */
      shader->tag_used(scene);
      array<Node *> used;
      used.push_back_slow(shader);
      mesh->set_used_shaders(used);
      /* Repacks the per-triangle shader ids; used_shaders alone does not. */
      mesh->tag_shader_modified();
      mesh->tag_update(scene, false);
      return true;
    });
  }

  void set_object_visible(int index, bool visible)
  {
    check_open();
    Object *object = object_at(index).object;
    edit_scene([&](Scene *scene) {
      const uint visibility = visible ? uint(PATH_RAY_VISIBILITY_ALL) : 0u;
      if (object->get_visibility() == visibility) {
        return false;
      }
      /* Hidden objects stay in the BVH; rays just ignore them. */
      object->set_visibility(visibility);
      object->tag_update(scene);
      return true;
    });
  }

  /* An equirectangular HDRI. rotation_deg turns the sky about world Z the
   * way a positive rotation turns an object (counter-clockwise from above);
   * the texture-type mapping inverts the lookup, which gives that sign. */
  void set_environment(const std::string &path, float strength, float rotation_deg)
  {
    check_open();
    edit_scene([&](Scene *scene) {
      unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
      EnvironmentTextureNode *env = graph->create_node<EnvironmentTextureNode>();
      env->set_filename(ustring(path));
      env->set_tex_mapping_rotation(make_float3(0.0f, 0.0f, rotation_deg * float(M_PI) / 180.0f));
      BackgroundNode *bg = graph->create_node<BackgroundNode>();
      bg->set_strength(strength);
      graph->connect(env->output("Color"), bg->input("Color"));
      graph->connect(bg->output("Background"), graph->output()->input("Surface"));
      set_world(scene, std::move(graph));
      add_sky_light(scene);
      return true;
    });
  }

  void set_environment_color(py::sequence color, float strength)
  {
    check_open();
    const float3 c = seq3(color);
    edit_scene([&](Scene *scene) {
      unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
      BackgroundNode *bg = graph->create_node<BackgroundNode>();
      bg->set_color(c);
      bg->set_strength(strength);
      graph->connect(bg->output("Background"), graph->output()->input("Surface"));
      set_world(scene, std::move(graph));
      return true;
    });
  }

  /* Background rays come out as alpha 0, so the app can draw its own
   * viewport gradient behind the render. */
  void set_transparent_background(bool on)
  {
    edit_scene([&](Scene *scene) {
      if (scene->background->get_transparent() == on) {
        return false;
      }
      scene->background->set_transparent(on);
      return true;
    });
  }

  /* Eye looks at target; Cycles cameras look down +Z in camera space. */
  void set_camera(py::sequence eye, py::sequence target, py::sequence up, float fov_deg)
  {
    check_open();
    const Transform tfm = look_at(seq3(eye), seq3(target), seq3(up));
    camera_changed_at_ = now_ms();
    edit_scene([&](Scene *scene) {
      Camera *cam = scene->camera;
      cam->set_matrix(tfm);
      cam->set_camera_type(CAMERA_PERSPECTIVE);
      cam->set_fov(fov_deg * float(M_PI) / 180.0f);
      /* Cycles' auto viewplane, through the setters so a switch back from
       * the parallel camera is tagged. */
      const float aspect = float(width_) / float(height_);
      if (width_ >= height_) {
        set_viewplane(cam, aspect, 1.0f);
      }
      else {
        set_viewplane(cam, 1.0f, 1.0f / aspect);
      }
      cam->need_flags_update = true;
      cam->need_device_update = true;
      return true;
    });
  }

  /* Parallel projection: the view shows `height` world units top to bottom.
   * Rays start on the eye's plane, so keep the eye in front of the model. */
  void set_camera_ortho(py::sequence eye, py::sequence target, py::sequence up, float height)
  {
    check_open();
    const Transform tfm = look_at(seq3(eye), seq3(target), seq3(up));
    camera_changed_at_ = now_ms();
    edit_scene([&](Scene *scene) {
      Camera *cam = scene->camera;
      cam->set_matrix(tfm);
      cam->set_camera_type(CAMERA_ORTHOGRAPHIC);
      const float half_h = 0.5f * height;
      set_viewplane(cam, half_h * float(width_) / float(height_), half_h);
      cam->need_flags_update = true;
      cam->need_device_update = true;
      return true;
    });
  }

  /* (Re)starts the render from sample 0. */
  void start()
  {
    check_open();
    py::gil_scoped_release release;
    finished_ = false;
    session_->reset(session_params_, buffer_params());
    session_->start();
    started_ = true;
  }

  /* The most samples a render takes. Once started, a change restarts it
   * from sample 0, like any other edit; a render that continued instead
   * would look finished for a moment before it picked the new work up. */
  void set_samples(int n)
  {
    check_open();
    if (n < 1) {
      throw py::value_error("samples must be at least 1");
    }
    py::gil_scoped_release release;
    session_params_.samples = n;
    session_->set_samples(n);
    if (started_) {
      finished_ = false;
      session_->reset(session_params_, buffer_params());
    }
  }

  /* Samples rendered so far; once finished, the render's total. */
  int samples()
  {
    check_open();
    if (poll_finished()) {
      return finished_samples_;
    }
    py::gil_scoped_release release;
    return session_->reset_pending() ? 0 : session_->progress.get_current_sample();
  }

  /* The render has rendered all it will (n samples, or fewer where adaptive
   * sampling stopped it early), handed its last frame (denoised, when on)
   * to frame(), and gone idle. Raises if Cycles reported an error, so a
   * caller waiting on this does not wait forever. */
  bool is_finished()
  {
    const bool finished = poll_finished();
    if (session_->progress.get_error()) {
      throw std::runtime_error("Cycles: " + session_->progress.get_error_message());
    }
    return finished;
  }

  void set_exposure(float exposure)
  {
    check_open();
    driver_->exposure = exposure;
    py::gil_scoped_release release;
    driver_->reconvert();
  }

  void set_view_transform(const std::string &name)
  {
    check_open();
    std::string n = name;
    for (char &ch : n) {
      ch = char(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (n == "standard") {
      driver_->view = VIEW_STANDARD;
    }
    else if (n == "agx") {
      driver_->view = VIEW_AGX;
    }
    else {
      throw py::value_error("view transform must be 'standard' or 'agx'");
    }
    py::gil_scoped_release release;
    driver_->reconvert();
  }

  /* None, or (frame_id, samples, ms_since_last_camera_change, rgba[h, w, 4]).
   * samples is the count in that image. */
  py::object frame()
  {
    check_open();
    {
      /* Handing a frame out is our "draw": it tells Cycles whether the image
       * since the last reset has been seen, which is what ready_to_reset()
       * reports. Before latest(), so that once it says so, the frame below
       * is that image or a newer one (the driver holds its mutex from the
       * copy to the end of the conversion). */
      py::gil_scoped_release release;
      session_->draw();
    }
    int id = 0, samples = 0;
    double t = 0.0;
    py::object rgba;
    if (!driver_->latest(id, samples, t, rgba)) {
      return py::none();
    }
    return py::make_tuple(id, samples, t - camera_changed_at_, rgba);
  }

  /* Blender's pacing for continuous changes (BlenderSession::view_draw):
   * every reset cancels the samples in flight, so resetting faster than one
   * sample takes means no frame ever comes. True once frame() has handed out
   * the image rendered after the last reset, and before start. Hold a
   * camera (or any) change while it is false and send the latest one when
   * it turns true. */
  bool ready_to_reset()
  {
    check_open();
    py::gil_scoped_release release;
    /* Cycles' flag is only cleared once the session thread applies the
     * reset, so a reset still waiting counts as not ready. */
    return !session_->reset_pending() && session_->ready_to_reset();
  }

  double last_convert_ms() const
  {
    return driver_ ? driver_->last_convert_ms.load() : 0.0;
  }

  void close()
  {
    if (session_) {
      py::gil_scoped_release release;
      session_->cancel(true);
      session_.reset();
      driver_ = nullptr;
    }
  }

 private:
  struct ObjectSlot {
    Object *object;
    Mesh *mesh;
  };

  void check_open() const
  {
    if (!session_) {
      throw std::runtime_error("renderer is closed");
    }
  }

  Shader *shader_at(const int index) const
  {
    if (index < 0 || index >= int(shaders_.size())) {
      throw py::index_error("no material " + std::to_string(index));
    }
    return shaders_[index];
  }

  ObjectSlot object_at(const int index) const
  {
    if (index < 0 || index >= int(objects_.size())) {
      throw py::index_error("no object " + std::to_string(index));
    }
    return objects_[index];
  }

  /* Scene edits take the scene mutex, which the session thread holds while
   * it updates the scene (BVH builds and all), so the GIL is dropped while
   * waiting. An edit that changed something restarts sampling once the
   * session runs. The reset is asked for under the same lock, as Blender's
   * sync does, so the session thread never applies an edit without it and
   * blends old samples into the new scene. The edit must not touch Python. */
  template<typename Edit> void edit_scene(const Edit &edit)
  {
    check_open();
    py::gil_scoped_release release;
    Scene *scene = session_->scene.get();
    thread_scoped_lock lock(scene->mutex);
    if (edit(scene) && started_) {
      finished_ = false;
      session_->reset(session_params_, buffer_params());
    }
  }

  /* Whether the latest render is over. The scene mutex is only tried: the
   * session thread holds it for whole scene updates (a big BVH build takes
   * seconds) and this is polled from the UI. While it is busy the last
   * answer stands, which is safe because every new render is asked for
   * through this class, and that clears it first. */
  bool poll_finished()
  {
    check_open();
    if (!started_) {
      return false;
    }
    py::gil_scoped_release release;
    Scene *scene = session_->scene.get();
    thread_scoped_lock lock(scene->mutex, std::try_to_lock);
    if (lock.owns_lock()) {
      int samples = 0;
      finished_ = session_->finished(samples);
      if (finished_) {
        finished_samples_ = samples;
      }
    }
    return finished_;
  }

  /* Lets Cycles sample the sky by where its light is (an importance map),
   * not only where rays happen to go. Without it a small bright source in
   * the sky, a studio's softbox or the sun, is found only by chance: renders
   * stay noisy for longer, and a sun lights the scene as flatly as an
   * overcast day while its glints come out as fireflies. Blender's World
   * does the same by default (Multiple Importance, map resolution 1024).
   * Cycles turns it off by itself for a plain-colour world. */
  void add_sky_light(Scene *scene)
  {
    if (sky_light_ != nullptr) {
      return;
    }
    BackgroundLight *light = scene->create_node<BackgroundLight>();
    array<Node *> used_shaders;
    used_shaders.push_back_slow(scene->default_background);
    light->set_used_shaders(used_shaders);
    light->set_use_mis(true);
    light->set_map_resolution(1024);
    Object *object = scene->create_node<Object>();
    object->set_geometry(light);
    object->set_tfm(transform_identity());
    object->set_visibility(PATH_RAY_VISIBILITY_ALL & ~PATH_RAY_VISIBILITY_CAMERA);
    light->tag_update(scene);
    object->tag_update(scene);
    sky_light_ = object;
  }

  static void set_world(Scene *scene, unique_ptr<ShaderGraph> graph)
  {
    Shader *shader = scene->default_background;
    shader->set_graph(std::move(graph));
    shader->tag_update(scene);
    scene->background->tag_update(scene);
  }

  static Transform look_at(const float3 e, const float3 c, const float3 u0)
  {
    const float3 f = normalize(c - e);
    const float3 r = normalize(cross(f, u0));
    const float3 u = cross(r, f);
    /* Columns: right, up, forward, position. Cycles' camera space is left-handed
     * (x right, y up, z forward), hence right = f x up rather than up x f. */
    return make_transform(r.x, u.x, f.x, e.x,
                          r.y, u.y, f.y, e.y,
                          r.z, u.z, f.z, e.z);
  }

  static void set_viewplane(Camera *cam, const float half_w, const float half_h)
  {
    cam->set_viewplane_left(-half_w);
    cam->set_viewplane_right(half_w);
    cam->set_viewplane_bottom(-half_h);
    cam->set_viewplane_top(half_h);
  }

  BufferParams buffer_params() const
  {
    BufferParams bp;
    bp.width = width_;
    bp.height = height_;
    bp.full_width = width_;
    bp.full_height = height_;
    return bp;
  }

  int width_, height_;
  SessionParams session_params_;
  SceneParams scene_params_;
  unique_ptr<SerpSession> session_;
  FrameDriver *driver_ = nullptr;
  vector<Shader *> shaders_;
  vector<ObjectSlot> objects_;
  Object *sky_light_ = nullptr;   /* the sky's importance map, once there is a sky */
  bool started_ = false;
  std::atomic<bool> finished_{false};
  std::atomic<int> finished_samples_{0};
  double camera_changed_at_ = 0.0;
};

/* Test hook: runs the display conversion on caller-supplied pixels.
 * rgba is premultiplied scene-linear (n, 4). Returns (u8[n, 4], the same
 * computed in float without the table and before quantization). */
static py::tuple view_transform_test(
    py::array_t<float, py::array::c_style | py::array::forcecast> rgba,
    const std::string &name,
    float exposure)
{
  if (rgba.ndim() != 2 || rgba.shape(1) != 4) {
    throw py::value_error("rgba must be (n, 4)");
  }
  const int view = name == "agx" ? VIEW_AGX : VIEW_STANDARD;
  const auto p = rgba.unchecked<2>();
  const ssize_t n = p.shape(0);
  py::array_t<uint8_t> u8({n, ssize_t(4)});
  py::array_t<float> fl({n, ssize_t(4)});
  auto o8 = u8.mutable_unchecked<2>();
  auto of = fl.mutable_unchecked<2>();
  for (ssize_t i = 0; i < n; i++) {
    uint8_t out[4];
    convert_pixel(p(i, 0), p(i, 1), p(i, 2), p(i, 3), exposure, view, out);
    float c[3] = {p(i, 0), p(i, 1), p(i, 2)};
    const float a = p(i, 3);
    if (a > 0.0f && a < 1.0f) {
      for (float &v : c) {
        v /= a;
      }
    }
    for (float &v : c) {
      v *= exposure;
    }
    if (view == VIEW_AGX) {
      float enc[3];
      agx_encode(c, enc);
      for (int k = 0; k < 3; k++) {
        c[k] = srgb_oetf(powf(::fmaxf(enc[k], 0.0f), 2.2f));
      }
    }
    else {
      for (float &v : c) {
        v = srgb_oetf(v);
      }
    }
    for (int k = 0; k < 4; k++) {
      o8(i, k) = out[k];
    }
    for (int k = 0; k < 3; k++) {
      of(i, k) = c[k];
    }
    of(i, 3) = ::fminf(::fmaxf(a, 0.0f), 1.0f);
  }
  return py::make_tuple(u8, fl);
}

PYBIND11_MODULE(_serpcycles, m)
{
  m.doc() = "Drive a Cycles interactive session from Python";
  m.attr("__version__") = "0.2.1";
  /* Where Cycles finds lib/ (compiled GPU kernels); the install prefix.
   * SERPCYCLES_LOG=info|debug|trace turns on Cycles' own log on stderr: at
   * info, every OptiX acceleration structure build says so. */
  m.def(
      "init",
      [](const std::string &path) {
        if (const char *level = getenv("SERPCYCLES_LOG")) {
          log_level_set(std::string(level));
        }
        path_init(path);
      },
      py::arg("path"));
  m.def("devices", [] {
    std::vector<std::string> out;
    for (const DeviceInfo &info : Device::available_devices()) {
      out.push_back(std::string(Device::string_from_type(info.type)) + ": " + info.description);
    }
    return out;
  });
  m.def("_view_transform",
        &view_transform_test,
        py::arg("rgba"),
        py::arg("name") = "standard",
        py::arg("exposure") = 1.0f);
  py::class_<Renderer>(m, "Renderer")
      .def(py::init<const std::string &, int, int>(),
           py::arg("device") = "OPTIX",
           py::arg("width") = 960,
           py::arg("height") = 540)
      .def_property_readonly("device_name", &Renderer::device_name)
      .def_property_readonly("_last_convert_ms", &Renderer::last_convert_ms)
      .def("set_denoise", &Renderer::set_denoise, py::arg("on") = true, py::arg("start_sample") = 1)
      .def("set_adaptive_sampling", &Renderer::set_adaptive_sampling, py::arg("on"))
      .def("add_material",
           &Renderer::add_material,
           py::arg("color"),
           py::arg("metallic") = 0.0f,
           py::arg("roughness") = 0.5f,
           py::arg("transmission") = 0.0f,
           py::arg("ior") = 1.5f,
           py::arg("dispersion") = 0.0f,
           py::arg("coat") = 0.0f)
      .def("set_material",
           &Renderer::set_material,
           py::arg("index"),
           py::arg("color"),
           py::arg("metallic") = 0.0f,
           py::arg("roughness") = 0.5f,
           py::arg("transmission") = 0.0f,
           py::arg("ior") = 1.5f,
           py::arg("dispersion") = 0.0f,
           py::arg("coat") = 0.0f)
      .def("add_mesh",
           &Renderer::add_mesh,
           py::arg("vertices"),
           py::arg("triangles"),
           py::arg("material"),
           py::arg("smooth") = true,
           py::arg("shadow_catcher") = false)
      .def("set_object_transform",
           &Renderer::set_object_transform,
           py::arg("index"),
           py::arg("matrix"))
      .def("set_object_material",
           &Renderer::set_object_material,
           py::arg("index"),
           py::arg("material"))
      .def("set_object_visible",
           &Renderer::set_object_visible,
           py::arg("index"),
           py::arg("visible"))
      .def("set_environment",
           &Renderer::set_environment,
           py::arg("path"),
           py::arg("strength") = 1.0f,
           py::arg("rotation_deg") = 0.0f)
      .def("set_environment_color",
           &Renderer::set_environment_color,
           py::arg("color"),
           py::arg("strength") = 1.0f)
      .def("set_transparent_background", &Renderer::set_transparent_background, py::arg("on"))
      .def("set_camera",
           &Renderer::set_camera,
           py::arg("eye"),
           py::arg("target"),
           py::arg("up"),
           py::arg("fov_deg"))
      .def("set_camera_ortho",
           &Renderer::set_camera_ortho,
           py::arg("eye"),
           py::arg("target"),
           py::arg("up"),
           py::arg("height"))
      .def("set_exposure", &Renderer::set_exposure, py::arg("exposure"))
      .def("set_view_transform", &Renderer::set_view_transform, py::arg("name"))
      .def("set_samples", &Renderer::set_samples, py::arg("n"))
      .def("samples", &Renderer::samples)
      .def("is_finished", &Renderer::is_finished)
      .def("start", &Renderer::start)
      .def("frame", &Renderer::frame)
      .def("ready_to_reset", &Renderer::ready_to_reset)
      .def("close", &Renderer::close);
}
