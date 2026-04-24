import os
import json
import glob
import math

def main():
    DATA_DIR = r"d:\电池寿命预测项目\FastCharge (1)"
    OUTPUT_DIR = r"d:\电池寿命预测项目\results_phase1"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
    print(f"Found {len(json_files)} files. Starting raw extraction...")
    
    results = []
    headers = "battery_id,cycle_life,F01_dQ_100_10,F07_EE_mean,F10_Tmax_mean\n"
    
    for i, fpath in enumerate(json_files):
        try:
            with open(fpath, 'r') as f:
                data = json.load(f)
            
            s = data.get('summary', {})
            q = s.get('discharge_capacity', [])
            ee = s.get('energy_efficiency', [])
            t = s.get('temperature_maximum', [])
            
            if len(q) >= 100:
                # 简单实现特征计算
                dq = q[99] - q[9]
                avg_ee = sum(ee[10:100]) / 90
                avg_t = sum(t[10:100]) / 90
                
                results.append(f"{os.path.basename(fpath)},{len(q)},{dq},{avg_ee},{avg_t}")
            
            if (i+1) % 20 == 0:
                print(f"Processed {i+1}/140")
        except:
            pass
            
    with open(os.path.join(OUTPUT_DIR, "features_raw.csv"), "w") as f:
        f.write(headers)
        f.write("\n".join(results))
    
    print("Done! features_raw.csv has been created.")

if __name__ == "__main__":
    main()
