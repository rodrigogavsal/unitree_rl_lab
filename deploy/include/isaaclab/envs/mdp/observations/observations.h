// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "isaaclab/envs/manager_based_rl_env.h"

// dependencias para el puente de rclcpp con un thread secundario
#ifdef USE_ROS2_VISION
    #include <rclcpp/rclcpp.hpp>
    #include <std_msgs/msg/float32_multi_array.hpp>
    #include <atomic>
    #include <chrono>
    #include <memory>
    #include <mutex>
    #include <thread>
#endif

namespace isaaclab {
    namespace mdp {
        #ifdef USE_ROS2_VISION
        struct ROS2HeightSubscriber {
            std::vector<float> latest_heights;
            std::mutex mtx;
            std::mutex lifecycle_mtx;
            rclcpp::Node::SharedPtr node;
            rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub;
            std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
            std::thread spin_thread;
            std::atomic<bool> initialized{false};
            std::atomic<bool> stop_requested{false};
            bool shutting_down = false;
            bool owns_rclcpp_context = false;

            ROS2HeightSubscriber() : latest_heights(187, -0.15f) {}

            ~ROS2HeightSubscriber() {
                shutdown();
            }

            ROS2HeightSubscriber(const ROS2HeightSubscriber&) = delete;
            ROS2HeightSubscriber& operator=(const ROS2HeightSubscriber&) = delete;

            void init() {
                if (initialized.load(std::memory_order_acquire)) return;

                std::lock_guard<std::mutex> lock(lifecycle_mtx);
                if (initialized.load(std::memory_order_relaxed) || shutting_down) return;

                stop_requested.store(false, std::memory_order_release);

                // 1. Inicializar rclcpp si el ejecutable principal no lo ha hecho
                if (!rclcpp::ok()) {
                    int argc = 0;
                    char **argv = nullptr;
                    rclcpp::init(argc, argv);
                    owns_rclcpp_context = true;
                }

                // 2. Crear el nodo, la suscripción y un executor dedicado cancelable
                node = rclcpp::Node::make_shared("ia_vision_subscriber");
                sub = node->create_subscription<std_msgs::msg::Float32MultiArray>(
                    "/ut/perception/height_vector", rclcpp::SensorDataQoS(),
                    [this](const std_msgs::msg::Float32MultiArray::SharedPtr msg) {
                        std::lock_guard<std::mutex> data_lock(mtx);
                        if (msg->data.size() == 187) {
                            latest_heights = msg->data;
                        }
                    });

                executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
                executor->add_node(node);

                // 3. Lanzar el hilo administrado (joinable) con bucle cancelable
                auto exec = executor;
                spin_thread = std::thread([this, exec]() {
                    while (!stop_requested.load(std::memory_order_acquire) && rclcpp::ok()) {
                        exec->spin_once(std::chrono::milliseconds(50));
                    }
                });

                initialized.store(true, std::memory_order_release);
            }

            void shutdown() {
                std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> exec_to_stop;
                std::thread thread_to_join;
                rclcpp::Node::SharedPtr node_to_remove;
                bool should_shutdown_rclcpp = false;

                {
                    std::lock_guard<std::mutex> lock(lifecycle_mtx);
                    shutting_down = true;
                    stop_requested.store(true, std::memory_order_release);
                    if (!initialized.load(std::memory_order_relaxed) &&
                        !spin_thread.joinable() && !executor && !node) {
                        return;
                    }
                    initialized.store(false, std::memory_order_release);
                    exec_to_stop = executor;
                    node_to_remove = node;
                    thread_to_join = std::move(spin_thread);
                    should_shutdown_rclcpp = owns_rclcpp_context;
                    owns_rclcpp_context = false;
                }

                // 1. Desbloquear spin_once() antes de esperar al hilo
                if (exec_to_stop) {
                    exec_to_stop->cancel();
                }

                // 2. Esperar a que termine el hilo secundario (evitando self-join)
                if (thread_to_join.joinable()) {
                    if (thread_to_join.get_id() != std::this_thread::get_id()) {
                        thread_to_join.join();
                    } else {
                        thread_to_join.detach();
                    }
                }

                // 3. Liberar recursos ROS 2 solo cuando el callback ya no puede ejecutarse
                if (exec_to_stop && node_to_remove) {
                    exec_to_stop->remove_node(node_to_remove);
                }
                {
                    std::lock_guard<std::mutex> lock(lifecycle_mtx);
                    sub.reset();
                    node.reset();
                    executor.reset();
                }

                // 4. Cerrar rclcpp solo si este suscriptor creó el contexto
                if (should_shutdown_rclcpp && rclcpp::ok()) {
                    rclcpp::shutdown();
                }
            }
        };

        // Instancia global única del escáner
        inline ROS2HeightSubscriber g_height_subscriber;
        #endif

        REGISTER_OBSERVATION(base_ang_vel){
            auto & asset = env->robot;
            auto & data = asset->data.root_ang_vel_b;
            return std::vector<float>(data.data(), data.data() + data.size());
        }

        REGISTER_OBSERVATION(projected_gravity){
            auto & asset = env->robot;
            auto & data = asset->data.projected_gravity_b;
            return std::vector<float>(data.data(), data.data() + data.size());
        }

        REGISTER_OBSERVATION(joint_pos){
            auto & asset = env->robot;
            std::vector<float> data;

            std::vector<int> joint_ids;
            try {
                joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();
            } catch(const std::exception& e) {
            }

            if(joint_ids.empty()){
                data.resize(asset->data.joint_pos.size());
                for(size_t i = 0; i < asset->data.joint_pos.size(); ++i)
                {
                    data[i] = asset->data.joint_pos[i];
                }
            }else{
                data.resize(joint_ids.size());
                for(size_t i = 0; i < joint_ids.size(); ++i){
                    data[i] = asset->data.joint_pos[joint_ids[i]];
                }
            }
            return data;
        }

        REGISTER_OBSERVATION(joint_pos_rel){
            auto & asset = env->robot;
            std::vector<float> data;

            data.resize(asset->data.joint_pos.size());
            for(size_t i = 0; i < asset->data.joint_pos.size(); ++i) {
                data[i] = asset->data.joint_pos[i] - asset->data.default_joint_pos[i];
            }

            try {
                std::vector<int> joint_ids;
                joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();
                if(!joint_ids.empty()) {
                    std::vector<float> tmp_data;
                    tmp_data.resize(joint_ids.size());
                    for(size_t i = 0; i < joint_ids.size(); ++i){
                        tmp_data[i] = data[joint_ids[i]];
                    }
                    data = tmp_data;
                }
            } catch(const std::exception& e) {}
            return data;
        }

        REGISTER_OBSERVATION(joint_vel_rel){
            auto & asset = env->robot;
            auto data = asset->data.joint_vel;

            try {
                const std::vector<int> joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();

                if(!joint_ids.empty()) {
                    data.resize(joint_ids.size());
                    for(size_t i = 0; i < joint_ids.size(); ++i) {
                        data[i] = asset->data.joint_vel[joint_ids[i]];
                    }
                }
            } catch(const std::exception& e) {}
            return std::vector<float>(data.data(), data.data() + data.size());
        }

        REGISTER_OBSERVATION(last_action){
            auto data = env->action_manager->action();
            return std::vector<float>(data.data(), data.data() + data.size());
        };

        REGISTER_OBSERVATION(velocity_commands){
            std::vector<float> obs(3);
            auto & joystick = env->robot->data.joystick;

            const auto cfg = env->cfg["commands"]["base_velocity"]["ranges"];

            obs[0] = std::clamp(joystick->ly(), cfg["lin_vel_x"][0].as<float>(), cfg["lin_vel_x"][1].as<float>());
            obs[1] = std::clamp(-joystick->lx(), cfg["lin_vel_y"][0].as<float>(), cfg["lin_vel_y"][1].as<float>());
            obs[2] = std::clamp(-joystick->rx(), cfg["ang_vel_z"][0].as<float>(), cfg["ang_vel_z"][1].as<float>());

            return obs;
        }

        REGISTER_OBSERVATION(gait_phase){
            float period = params["period"].as<float>();
            float delta_phase = env->step_dt * (1.0f / period);

            env->global_phase += delta_phase;
            env->global_phase = std::fmod(env->global_phase, 1.0f);

            std::vector<float> obs(2);
            obs[0] = std::sin(env->global_phase * 2 * M_PI);
            obs[1] = std::cos(env->global_phase * 2 * M_PI);
            return obs;
        }

        #ifdef USE_ROS2_VISION
        REGISTER_OBSERVATION(height_scanner){
            // 1. Asegurarnos de que el nodo de visión está corriendo
            g_height_subscriber.init();

            // 2. Extraer el último mapa conocido a la velocidad de la CPU
            std::vector<float> obs;{
                std::lock_guard<std::mutex> lock(g_height_subscriber.mtx);
                obs = g_height_subscriber.latest_heights;
            }

            return obs;
            // std::vector<float> obs(187, -0.1f); // Fuerzas suelo liso
            // return obs;
        }
        #endif
    }
}