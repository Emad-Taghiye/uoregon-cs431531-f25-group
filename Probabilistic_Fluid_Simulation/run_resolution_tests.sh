#!/bin/bash

# CONFIG
CPU_BIN="/home/shayansh/test/uoregon-cs431531-f25-group/Probabilistic_Fluid_Simulation/src/cpu_build/fluidsim_cpu"
GPU_BIN="/home/shayansh/test/uoregon-cs431531-f25-group/Probabilistic_Fluid_Simulation/cuda_build/fluidsim_cuda"

# Change these paths to yours
INPUT_IMAGE="/home/shayansh/test/uoregon-cs431531-f25-group/Probabilistic_Fluid_Simulation/inputs/images/baboon.png"
OUT_DIR="./out/"
VEL_DIR="/home/shayansh/test/uoregon-cs431531-f25-group/Probabilistic_Fluid_Simulation/inputs/velocity_fields/perlin/T0"

# Output CSV
CSV_FILE="resolution_benchmark.csv"

# Resolutions to test
resolutions=(64 128 256 512 1024 2048)

# CSV Header
echo "platform,resolution,runtime_us" > $CSV_FILE

# FUNCTION TO RUN SIMULATION AND EXTRACT TIME
run_sim() {
    platform=$1
    binary=$2
    res=$3

    vel="${VEL_DIR}/PerlinRG_${res}.png"

    echo "Running ${platform} for ${res}x${res}..."

    # Run and capture full output
    output=$($binary 200 100 0.01 $INPUT_IMAGE $vel $OUT_DIR 2>&1)

    # Extract runtime")
    time_us=$(echo "$output" | grep -oP "\d+(?= us)")

    if [[ -z "$time_us" ]]; then
        echo "WARNING: No time found for ${platform} ${res}"
        time_us="NA"
    fi

    # Write row to CSV
    echo "${platform},${res},${time_us}" >> $CSV_FILE
}

# MAIN LOOP
for res in "${resolutions[@]}"; do

    # GPU run
    run_sim "GPU" $GPU_BIN $res

    # CPU run
    run_sim "CPU" $CPU_BIN $res

done
echo "DONE! Results written to: $CSV_FILE"
