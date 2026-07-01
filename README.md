# ACC 2025 Autonomous Taxi Mission (Code_Qcar2)

This repository contains the autonomous taxi mission code for the Quanser ACC 2025 Phase 1 competition. The vehicle navigates a city roadmap, autonomously detects passengers using LiDAR, and drops them off at a central Hub in an infinite continuous loop.

## Overview

The main script is `acc_taxi_mission.py`, which controls the vehicle using a Finite State Machine (FSM). The states include:
- **IDLE_HUB**: Waiting at the main Hub (Node 10) for a new passenger to spawn.
- **PATROLLING**: Navigating randomly across the city to find a passenger.
- **PASSENGER_LOADING**: The passenger is detected and the car stops to pick them up.
- **NAV_TO_DROPOFF**: Navigating back to the Hub (Node 10) to drop off the passenger, and repeating the cycle.

### LiDAR Geometric Detection
The system uses a pure geometric LiDAR filtering approach to detect the passenger without relying on YOLO/Vision:
1. A static obstacle map is loaded at initialization, containing the exact positions of all traffic lights and signs (Stop, Yield, Roundabout) from `Setup_Real_Scenario.py`.
2. During patrol, the LiDAR continuously scans the environment.
3. Points far from the drivable road network are ignored.
4. Points that fall within a 0.15m radius of known static obstacles are discarded.
5. Any remaining valid points are assumed to be a foreign object (the passenger). The vehicle calculates the closest node and reroutes to pick them up!

## Project Structure
- `acc_taxi_mission.py`: The main autonomous mission FSM.
- `Setup_Real_Scenario.py`: QLabs script to spawn all map elements, signs, and traffic lights.
- `core/`: Core path-planning, pure pursuit controllers, and localization utilities.
- `qvl/`: Quanser Virtual Labs hardware-in-the-loop interfaces.
- `hal/` & `pal/`: Hardware and product abstraction libraries.

## Setup & Running
1. Ensure your Quanser QLabs virtual environment is running and connected.
2. The virtual environment must have `numpy`, `opencv-python`, and the `quanser-api` installed.
3. Open a terminal in this `Code_Qcar2` directory and run:
   ```bash
   python acc_taxi_mission.py
   ```
4. The system will connect, spawn all obstacles and a random passenger, and the taxi will begin its mission loop!
