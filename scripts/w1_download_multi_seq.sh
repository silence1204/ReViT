#!/bin/bash
# 下载多条 Boreas 序列（相机图 + GT + 标定）
# 用法: bash scripts/w1_download_multi_seq.sh
set -u

S3="https://boreas.s3.us-west-2.amazonaws.com"
DATA="/var/tmp/ljq2/data/boreas"
LOG="/var/tmp/ljq2/download_multi.log"

# 待下载序列（跳过已下载的 boreas-2020-11-26-13-58）
SEQS=(
    "boreas-2021-02-09-12-55"
    "boreas-2020-12-04-14-30"
    "boreas-2021-01-26-10-58"
)

FRAMES_PER_SEQ=500   # 间隔采样帧数

echo "=== 多序列下载开始 $(date) ===" | tee "$LOG"

for seq in "${SEQS[@]}"; do
    echo "" | tee -a "$LOG"
    echo "=== [$seq] $(date) ===" | tee -a "$LOG"
    mkdir -p "$DATA/$seq/applanix" "$DATA/$seq/calib" "$DATA/$seq/camera"

    # 1. GT (camera_poses.csv)
    if [ ! -f "$DATA/$seq/applanix/camera_poses.csv" ]; then
        echo "  下载 camera_poses.csv..." | tee -a "$LOG"
        curl -s -o "$DATA/$seq/applanix/camera_poses.csv" \
            "$S3/$seq/applanix/camera_poses.csv"
    fi

    # 2. 标定
    for f in T_applanix_lidar.txt T_camera_lidar.txt P_camera.txt; do
        if [ ! -f "$DATA/$seq/calib/$f" ]; then
            curl -s -o "$DATA/$seq/calib/$f" "$S3/$seq/calib/$f"
        fi
    done
    if [ ! -f "$DATA/$seq/calib/camera0_intrinsics.yaml" ]; then
        curl -s -o "$DATA/$seq/calib/camera0_intrinsics.yaml" "$S3/$seq/calib/camera0_intrinsics.yaml"
    fi

    # 3. 列相机文件
    echo "  列出相机文件..." | tee -a "$LOG"
    curl -s "$S3/?list-type=2&prefix=$seq/camera/&max-keys=3000" \
        | grep -oP '(?<=<Key>)[^<]+' \
        | grep '\.png$' > /tmp/${seq}_files.txt
    n_total=$(wc -l < /tmp/${seq}_files.txt)
    echo "  共 $n_total 帧可用" | tee -a "$LOG"

    # 4. 间隔采样下载
    step=$(( n_total / FRAMES_PER_SEQ ))
    [ $step -lt 1 ] && step=1
    i=0; downloaded=0
    while read -r key; do
        if [ $(( i % step )) -eq 0 ]; then
            fname=$(basename "$key")
            if [ ! -f "$DATA/$seq/camera/$fname" ]; then
                curl -s -o "$DATA/$seq/camera/$fname" "$S3/$key"
                downloaded=$((downloaded + 1))
            fi
        fi
        i=$((i + 1))
    done < /tmp/${seq}_files.txt
    echo "  完成: 下载 $downloaded 帧 (step=$step)" | tee -a "$LOG"
done

echo "" | tee -a "$LOG"
echo "=== 全部完成 $(date) ===" | tee -a "$LOG"
echo "=== 各序列帧数 ===" | tee -a "$LOG"
for seq in "${SEQS[@]}"; do
    n=$(ls "$DATA/$seq/camera/"*.png 2>/dev/null | wc -l)
    echo "  $seq: $n 帧" | tee -a "$LOG"
done
