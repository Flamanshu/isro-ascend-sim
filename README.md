# ISRO IRoC-U 2026 (ASCEND) — Distributed Drone Simulation

Distributed ROS 2 Jazzy (Ubuntu VM) + Gazebo Harmonic (macOS) simulation for GPS-denied autonomous terrain search.

## Quick Launch (macOS)
1. Terminal 1: `export GZ_SIM_RESOURCE_PATH=~/isro-ascend-sim:$GZ_SIM_RESOURCE_PATH && gz sim -s ~/isro-ascend-sim/worlds/arena.sdf`
2. Terminal 2: `gz sim -g`
