import pandas as pd
import shutil

# Files
INPUT_FILE = 'smartphones.csv'
BACKUP_FILE = 'smartphones_backup_before_fix.csv'

def fix_rom_levels():
    print(f"Reading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    
    # 1. Create a backup
    shutil.copyfile(INPUT_FILE, BACKUP_FILE)
    print(f"Backup saved to {BACKUP_FILE}\n")

    # 2. Sort by Brand, Model, then Price (Low -> High)
    # This is crucial: we want to process the cheapest version first
    df = df.sort_values(by=['Brand', 'Model', 'Launched Price (USA)'])

    def upgrade_rom_logic(group):
        # If there's only 1 phone in this group, nothing to compare/upgrade
        if len(group) < 2:
            return group
        
        # Convert to list of dictionaries to modify easily
        rows = group.to_dict('records')
        
        # Start tracking with the first phone's ROM
        # We assume the cheapest one has the correct "base" ROM
        previous_rom = rows[0]['ROM']
        previous_ram = rows[0]['RAM']
        previous_price = rows[0]['Launched Price (USA)']
        
        # Iterate starting from the SECOND phone (index 1)
        for i in range(1, len(rows)):
            current_rom = rows[i]['ROM']
            current_ram = rows[i]['RAM']
            current_price = rows[i]['Launched Price (USA)']
            
            # CONDITION:
            # If (Price is higher OR RAM is higher) AND (ROM is <= Previous ROM)
            # Then: We assume this is a higher tier model and double the ROM
            is_higher_tier = (current_price > previous_price) or (current_ram > previous_ram)
            
            if is_higher_tier and current_rom <= previous_rom:
                # Double the ROM based on the PREVIOUS valid ROM
                new_rom = previous_rom * 2
                
                print(f"Fixing {rows[i]['Brand']} {rows[i]['Model']}:")
                print(f"   Tier {i}: ${current_price} | {current_ram}GB RAM")
                print(f"   -> Upgrading ROM: {current_rom}GB to {new_rom}GB")
                
                rows[i]['ROM'] = new_rom
                
                # Update our tracker to this new higher ROM
                previous_rom = new_rom
            else:
                # If it was already higher (e.g. data was correct), just update tracker
                previous_rom = current_rom
            
            # Update RAM/Price trackers for the next comparison
            previous_ram = current_ram
            previous_price = current_price

        return pd.DataFrame(rows)

    # 3. Apply the logic to each Brand/Model group
    print("Scanning for upgradeable tiers...")
    df_fixed = df.groupby(['Brand', 'Model'], group_keys=False).apply(upgrade_rom_logic)

    # 4. Remove exact duplicates if any remain (just in case)
    df_clean = df_fixed.drop_duplicates(subset=['Brand', 'Model', 'RAM', 'ROM', 'Launched Price (USA)'])

    # 5. Save
    df_clean.to_csv(INPUT_FILE, index=False)
    print("\n" + "="*40)
    print(f"Done! {INPUT_FILE} has been updated.")
    print("="*40)

if __name__ == "__main__":
    fix_rom_levels()