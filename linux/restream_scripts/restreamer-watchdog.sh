#!/bin/bash

# --- CONFIGURATION ---
URL="http://localhost:8080"
LOG_FILE="/home/psaguanpong/watchdog.log"
MAINTENANCE_FILE="/home/psaguanpong/STOP_WATCHDOG"

# --- LOGGING FUNCTION ---
log_msg() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') - $1" >> "$LOG_FILE"
}

# Check for maintenance mode
if [ -f "$MAINTENANCE_FILE" ]; then
    log_msg "[INFO] Maintenance mode active. Skipping."
    exit 0
fi

# 1. Check if UI is up
if ! curl -s --head --request GET "$URL" | grep "200 OK" > /dev/null; then
    log_msg "[ERROR] UI is down. Restarting container..."
    docker restart restreamer > /dev/null
    sleep 15
    docker restart restreamer > /dev/null
    log_msg "[OK] Restreamer restarted twice"
    exit 0
fi