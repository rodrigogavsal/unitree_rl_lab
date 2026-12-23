#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace {

struct TelemetryLogger {
    std::filesystem::path csv_path;
    std::ofstream ofs;
    unitree::robot::go2::subscription::SportModeState::SharedPtr highstate;
    long step_count = 0;
    std::chrono::steady_clock::time_point t0{};
    std::chrono::steady_clock::time_point last_step_tp{};
    std::vector<float> prev_action;
    bool has_prev_action = false;

    explicit TelemetryLogger(const std::string& path)
        : csv_path(path)
    {
        highstate = std::make_shared<unitree::robot::go2::subscription::SportModeState>("rt/sportmodestate");
        spdlog::info("Telemetry enabled -> CSV: {}", csv_path.string());
    }

    ~TelemetryLogger() {
        close();
    }

    void open() {
        close();
        if (csv_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(csv_path.parent_path(), ec);
        }
        ofs.open(csv_path, std::ios::out | std::ios::trunc);
        if (!ofs.is_open()) {
            spdlog::error("Failed to open telemetry CSV file: {}", csv_path.string());
            return;
        }
        ofs << std::fixed << std::setprecision(6);

        step_count = 0;
        has_prev_action = false;
        prev_action.clear();
        t0 = std::chrono::steady_clock::now();
        last_step_tp = t0;

        ofs << "step,time_s,step_dt_ms,"
            << "cmd_vx,cmd_vy,cmd_wz,"
            << "has_highstate,pos_x,pos_y,pos_z,vel_bx,vel_by,vel_bz,"
            << "error_vel_xy,error_vel_yaw,"
            << "ang_vel_x,ang_vel_y,ang_vel_z,"
            << "proj_grav_x,proj_grav_y,proj_grav_z,"
            << "tilt_rad,bad_orientation_08,bad_orientation_10,"
            << "action_rate_l2,action_norm_l2,action_max_abs,"
            << "torque_rms_nm,energy_w,joint_pos_dev_l2,joint_vel_rms,"
            << "has_lidar,h_min,h_max,h_mean,h_std,h_valid_ratio";
        for (int i = 0; i < 12; ++i) { ofs << ",act_" << i; }
        for (int i = 0; i < 12; ++i) { ofs << ",q_" << i; }
        for (int i = 0; i < 12; ++i) { ofs << ",dq_" << i; }
        ofs << "\n";
        ofs.flush();
    }

    void close() {
        if (ofs.is_open()) {
            ofs.flush();
            ofs.close();
        }
    }

    void log_step(isaaclab::ManagerBasedRLEnv* rl_env) {
        if (!ofs.is_open() || rl_env == nullptr || rl_env->robot == nullptr) {
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        const double time_s = std::chrono::duration<double>(now - t0).count();
        const double step_dt_ms = (step_count == 0)
            ? static_cast<double>(rl_env->step_dt) * 1000.0
            : std::chrono::duration<double, std::milli>(now - last_step_tp).count();
        last_step_tp = now;

        const auto& robot_data = rl_env->robot->data;

        // 1. Velocity commands (matching observations.h clamping)
        double cmd_vx = 0.0, cmd_vy = 0.0, cmd_wz = 0.0;
        if (robot_data.joystick != nullptr && rl_env->cfg["commands"]["base_velocity"]["ranges"].IsDefined()) {
            const auto ranges = rl_env->cfg["commands"]["base_velocity"]["ranges"];
            cmd_vx = std::clamp(
                static_cast<double>(robot_data.joystick->ly()),
                ranges["lin_vel_x"][0].as<double>(),
                ranges["lin_vel_x"][1].as<double>()
            );
            cmd_vy = std::clamp(
                static_cast<double>(-robot_data.joystick->lx()),
                ranges["lin_vel_y"][0].as<double>(),
                ranges["lin_vel_y"][1].as<double>()
            );
            cmd_wz = std::clamp(
                static_cast<double>(-robot_data.joystick->rx()),
                ranges["ang_vel_z"][0].as<double>(),
                ranges["ang_vel_z"][1].as<double>()
            );
        }

        // 2. HighState (ground-truth MuJoCo position and velocity via rt/sportmodestate)
        int has_hs = 0;
        double pos_x = std::numeric_limits<double>::quiet_NaN();
        double pos_y = std::numeric_limits<double>::quiet_NaN();
        double pos_z = std::numeric_limits<double>::quiet_NaN();
        double vel_bx = std::numeric_limits<double>::quiet_NaN();
        double vel_by = std::numeric_limits<double>::quiet_NaN();
        double vel_bz = std::numeric_limits<double>::quiet_NaN();
        double err_vel_xy = std::numeric_limits<double>::quiet_NaN();

        if (highstate && !highstate->isTimeout()) {
            Eigen::Vector3f pos_w;
            Eigen::Vector3f vel_w;
            {
                std::lock_guard<std::mutex> lock(highstate->mutex_);
                pos_w = highstate->position();
                vel_w = highstate->velocity();
            }
            const Eigen::Vector3f vel_b = robot_data.root_quat_w.conjugate() * vel_w;
            has_hs = 1;
            pos_x = static_cast<double>(pos_w.x());
            pos_y = static_cast<double>(pos_w.y());
            pos_z = static_cast<double>(pos_w.z());
            vel_bx = static_cast<double>(vel_b.x());
            vel_by = static_cast<double>(vel_b.y());
            vel_bz = static_cast<double>(vel_b.z());
            err_vel_xy = std::hypot(cmd_vx - vel_bx, cmd_vy - vel_by);
        }

        const double ang_vx = static_cast<double>(robot_data.root_ang_vel_b.x());
        const double ang_vy = static_cast<double>(robot_data.root_ang_vel_b.y());
        const double ang_vz = static_cast<double>(robot_data.root_ang_vel_b.z());
        const double err_vel_yaw = std::abs(cmd_wz - ang_vz);

        const double pg_x = static_cast<double>(robot_data.projected_gravity_b.x());
        const double pg_y = static_cast<double>(robot_data.projected_gravity_b.y());
        const double pg_z = static_cast<double>(robot_data.projected_gravity_b.z());
        const double tilt_rad = std::acos(std::clamp(-pg_z, -1.0, 1.0));
        const int bad_08 = (tilt_rad > 0.8) ? 1 : 0;
        const int bad_10 = (tilt_rad > 1.0) ? 1 : 0;

        // 3. Policy actions
        const std::vector<float> act = rl_env->action_manager->action();
        double act_rate_sq = 0.0;
        double act_norm_sq = 0.0;
        double act_max_abs = 0.0;
        for (size_t i = 0; i < act.size(); ++i) {
            const double a = static_cast<double>(act[i]);
            act_norm_sq += a * a;
            act_max_abs = std::max(act_max_abs, std::abs(a));
            if (has_prev_action && i < prev_action.size()) {
                const double da = a - static_cast<double>(prev_action[i]);
                act_rate_sq += da * da;
            }
        }
        const double act_rate_l2 = has_prev_action ? std::sqrt(act_rate_sq) : 0.0;
        const double act_norm_l2 = std::sqrt(act_norm_sq);
        prev_action = act;
        has_prev_action = true;

        // 4. Joint kinematics, torques & power
        const size_t n_joints = robot_data.joint_ids_map.size();
        double pos_dev_sq = 0.0;
        double vel_sq = 0.0;
        for (size_t i = 0; i < n_joints; ++i) {
            const double dq_rel = static_cast<double>(robot_data.joint_pos[i] - robot_data.default_joint_pos[i]);
            const double vel = static_cast<double>(robot_data.joint_vel[i]);
            pos_dev_sq += dq_rel * dq_rel;
            vel_sq += vel * vel;
        }
        const double joint_pos_dev_l2 = std::sqrt(pos_dev_sq);
        const double joint_vel_rms = n_joints > 0 ? std::sqrt(vel_sq / static_cast<double>(n_joints)) : 0.0;

        double tau_sq = 0.0;
        double energy_w = 0.0;
        if (FSMState::lowstate && n_joints > 0) {
            std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
            for (size_t i = 0; i < n_joints; ++i) {
                const int sdk_idx = static_cast<int>(robot_data.joint_ids_map[i]);
                const double tau = static_cast<double>(FSMState::lowstate->msg_.motor_state()[sdk_idx].tau_est());
                const double dq = static_cast<double>(FSMState::lowstate->msg_.motor_state()[sdk_idx].dq());
                tau_sq += tau * tau;
                energy_w += std::abs(dq) * std::abs(tau);
            }
        }
        const double torque_rms_nm = n_joints > 0 ? std::sqrt(tau_sq / static_cast<double>(n_joints)) : 0.0;

        // 5. Optional LiDAR height_scan summary
        int has_lidar = 0;
        double h_min = 0.0, h_max = 0.0, h_mean = 0.0, h_std = 0.0, h_valid_ratio = 0.0;
        #ifdef USE_ROS2_VISION
        {
            std::vector<float> heights_copy;
            {
                std::lock_guard<std::mutex> lock(isaaclab::mdp::g_height_subscriber.mtx);
                if (isaaclab::mdp::g_height_subscriber.initialized) {
                    heights_copy = isaaclab::mdp::g_height_subscriber.latest_heights;
                }
            }
            if (!heights_copy.empty()) {
                has_lidar = 1;
                double sum = 0.0, sum_sq = 0.0;
                h_min = std::numeric_limits<double>::infinity();
                h_max = -std::numeric_limits<double>::infinity();
                size_t valid_cnt = 0;
                for (float v_f : heights_copy) {
                    const double v = static_cast<double>(v_f);
                    if (std::isfinite(v)) {
                        h_min = std::min(h_min, v);
                        h_max = std::max(h_max, v);
                        sum += v;
                        sum_sq += v * v;
                        ++valid_cnt;
                    }
                }
                if (valid_cnt > 0) {
                    h_mean = sum / static_cast<double>(valid_cnt);
                    const double var = std::max(0.0, (sum_sq / static_cast<double>(valid_cnt)) - h_mean * h_mean);
                    h_std = std::sqrt(var);
                    h_valid_ratio = static_cast<double>(valid_cnt) / static_cast<double>(heights_copy.size());
                } else {
                    h_min = 0.0;
                    h_max = 0.0;
                }
            }
        }
        #endif

        ofs << step_count << "," << time_s << "," << step_dt_ms << ","
            << cmd_vx << "," << cmd_vy << "," << cmd_wz << ","
            << has_hs << "," << pos_x << "," << pos_y << "," << pos_z << ","
            << vel_bx << "," << vel_by << "," << vel_bz << ","
            << err_vel_xy << "," << err_vel_yaw << ","
            << ang_vx << "," << ang_vy << "," << ang_vz << ","
            << pg_x << "," << pg_y << "," << pg_z << ","
            << tilt_rad << "," << bad_08 << "," << bad_10 << ","
            << act_rate_l2 << "," << act_norm_l2 << "," << act_max_abs << ","
            << torque_rms_nm << "," << energy_w << "," << joint_pos_dev_l2 << "," << joint_vel_rms << ","
            << has_lidar << "," << h_min << "," << h_max << "," << h_mean << "," << h_std << "," << h_valid_ratio;

        for (size_t i = 0; i < 12; ++i) {
            ofs << "," << (i < act.size() ? act[i] : 0.0f);
        }
        for (size_t i = 0; i < 12; ++i) {
            ofs << "," << (i < n_joints ? robot_data.joint_pos[i] : 0.0f);
        }
        for (size_t i = 0; i < 12; ++i) {
            ofs << "," << (i < n_joints ? robot_data.joint_vel[i] : 0.0f);
        }
        ofs << "\n";

        if ((step_count % 10) == 0) {
            ofs.flush();
        }
        ++step_count;
    }
};

} // namespace

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    std::filesystem::path policy_onnx = policy_dir / "exported" / "policy.onnx";
    if (!param::policy_file.empty()) {
        std::filesystem::path requested(param::policy_file);
        if (requested.is_absolute() || std::filesystem::exists(requested)) {
            policy_onnx = requested;
        } else {
            policy_onnx = policy_dir / "exported" / requested;
        }
    }
    if (!std::filesystem::exists(policy_onnx)) {
        spdlog::error("ONNX policy file not found: {}", policy_onnx.string());
        std::exit(1);
    }
    spdlog::info("Loading ONNX policy: {}", policy_onnx.string());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_onnx);

    if (!param::telemetry_csv.empty()) {
        auto logger = std::make_shared<TelemetryLogger>(param::telemetry_csv);
        this->on_enter_callback = [logger]() {
            logger->open();
        };
        this->on_step_callback = [this, logger]() {
            logger->log_step(this->env.get());
        };
        this->on_exit_callback = [logger]() {
            logger->close();
        };
    }

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );
}

void State_RLBase::run()
{
    auto action = env->action_manager->processed_actions();
    for(int i(0); i < env->robot->data.joint_ids_map.size(); i++) {
        lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = action[i];
    }
}
