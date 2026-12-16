import pandas as pd
import numpy as np
import re
import json
import time


df = pd.read_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/Compounds.csv')



# Function to strip clean the compound formula

def clean_formula(formula):
    return (formula
            .replace('(hexagonal)', '')
            .replace('−δ', '')
            .replace('-δ', '')
            .strip()
            )

def without_oxygen_part(formula):
    f= clean_formula(str(formula))
    f = re.sub(r'O.*$','O',f)
    return f

df['No Oxygen Part'] = df.iloc[:,0].apply(without_oxygen_part)

compounds = df["No Oxygen Part"].to_numpy().flatten()

df = df.drop_duplicates(subset='No Oxygen Part')
# Function to tokenize the formula into elements and their amounts
def tokenize_formula(formula):
    formula = clean_formula(formula)
    return [(el, float(num) if num else 1.0)
            for el, num in re.findall(r'([A-Z][a-z]?)(\d*\.?\d*)', formula)]

# Function to check if the total sum of the cations at A or B site is close to 1.0 within a tolerance      
def close_to_one(x, tol=1e-6):
    return abs(x - 1.0) < tol

# Function to split the cations into A and B sites based on the defined rules of perovskite structures
def split_ab_sites(formula):
    tokens = tokenize_formula(formula)
    if not tokens:
        return [], []

    cations = [(el, amt) for el, amt in tokens if el != 'O'] # Dropping oxygen as it is not a cation
    if len(cations) == 1:
        return [cations[0]], [] 
        # If there's only one cation, assign it to the A site 
        # (not possible for a parts perovskite but I handle it for completeness)

    a_site = []
    i = 0

    if cations[0][1] == 1.0 and len(cations) > 1 and cations[1][1] != 1.0:
        a_site.append(cations[0]) 
        # If the first cation has an amount of 1.0 and the second cation does not, 
        #assign the first cation to the A site and move on to the next cation for B site
        i = 1 
    else:
        running = 0.0
        # Loop through the cations and keep adding them to the A site 
        # until the total sum of their amounts is close to 1.0 or 
        # exceeds 1.0, or I have added 3 cations to the A site
        while i < len(cations) and len(a_site) < 3: 
            el, amt = cations[i]
            a_site.append((el, amt))
            running += amt
            i += 1
            if close_to_one(running): # If the total sum of the amounts of the cations in the A site is close to 1.0,
                break
            if running > 1.0: # If the total sum of the amounts of the cations in the A site exceeds 1.0,
                break

    b_site = [] 
    running = 0.0
    while i < len(cations) and len(b_site) < 3: # Doing the same for the B site
        el, amt = cations[i]
        b_site.append((el, amt))
        running += amt
        i += 1
        if close_to_one(running):
            break
        if running > 1.0:
            break

    a_sum = sum(amt for _, amt in a_site)
    

    if a_sum == 3:
        a_site = [(el, round(amt / 3.0, 6)) for el, amt in a_site]
        b_site = [(el, round(amt / 3.0, 6)) for el, amt in b_site]
    
    if a_sum == 7:
        a_site = [(el, round(amt / 7.0, 6)) for el, amt in a_site]
        b_site = [(el, round(amt / 7.0, 6)) for el, amt in b_site]


    return a_site, b_site

def build_dataframe(compounds): # Final DataFrame builder function calling the split_ab_sites function
    rows = []
    for compound in compounds:
        a_site, b_site = split_ab_sites(compound)
        row = {'compound': compound}
        for j in range(3):
            row[f'A{j+1}_site_element'] = a_site[j][0] if j < len(a_site) else ''
            row[f'A{j+1}_site_formula'] = a_site[j][1] if j < len(a_site) else ''
            row[f'B{j+1}_site_element'] = b_site[j][0] if j < len(b_site) else ''
            row[f'B{j+1}_site_formula'] = b_site[j][1] if j < len(b_site) else ''
        rows.append(row)
    return pd.DataFrame(rows)

df2 = build_dataframe(compounds)

def is_hex(df2, col = 'Compound Name'):
    df2["Is Hex"] = df[col].str.contains(r"\(hexagonal\)", regex = True).astype(int)
    return df2

df3 = is_hex(df2)

site_cols = [col for col in df3.columns if col != 'compound']
df_merged = df.join(df2[site_cols])


shannon = json.load(open("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/shannon_radii.json"))

# Fix shannon_1: cast charge and CN to int

s_radii = {}
for key, values in shannon.items():
    parts = key.split("_") # (element, charge, cn)
    s_radii[(parts[0], int(parts[1]), int(parts[2]))] = values  # {(element, charge, cn): radius}


# Function to get available charges for a given element and coordination number from the Shannon database
def get_available_charges(element, cn): 
    return sorted(set(c for (el, c, n) in s_radii if el == element and n == cn))

def infer_charges(row):
    a_site, b_site = [], []
    
    # Loop through the A and B site columns to extract the elements and their amounts, 
    # and store them in separate lists for A and B sites
    for i in range(1, 4):
        el_a = row.get(f'A{i}_site_element')
        st_a = row.get(f'A{i}_site_formula')
        if pd.notna(el_a) and el_a != "":
            a_site.append((el_a, float(st_a) if pd.notna(st_a) and st_a != "" else 1.0)) 

        el_b = row.get(f'B{i}_site_element')
        st_b = row.get(f'B{i}_site_formula')
        if pd.notna(el_b) and el_b != "":
            b_site.append((el_b, float(st_b) if pd.notna(st_b) and st_b != "" else 1.0))

    # If there are no cations in either the A or B site, return empty dictionaries for both sites (crash safety)
    if not a_site and not b_site:
        return {}, {}

    
    # The target charge for a perovskite structure is typically around 6.0 (considering the oxygen anions), 
    # so I find combinations of charges for the cations in the A and B sites that sum up to this target charge. 
    # I have used the Shannon database to get the available charges for each element based on their 
    # coordination number (12 for A site and 6 for B site), and then I have iterated through all possible 
    # combinations of these charges to find the best match to the target charge.
    target_charge = 6.0
    global a_charge_options, b_charge_options
   # Build charge option lists per site
    a_charge_options = []
    for el, _ in a_site:
        a_charge_options.append(get_available_charges(el, 12))

    b_charge_options = []
    for el, _ in b_site:
        b_charge_options.append(get_available_charges(el, 6))

    # Fallback if no CN-specific charge found
    for i, (el, _) in enumerate(a_site):
        if not a_charge_options[i]:
            a_charge_options[i] = sorted(set(c for (e, c, n) in s_radii if e == el))
            if not a_charge_options[i]:
                a_charge_options[i] = [2, 3]

    for i, (el, _) in enumerate(b_site):
        if not b_charge_options[i]:
            b_charge_options[i] = sorted(set(c for (e, c, n) in s_radii if e == el))
            if not b_charge_options[i]:
                b_charge_options[i] = [3, 4]

    from itertools import product
    best_combo = None
    best_diff = float("inf")
    for a_combo in product(*a_charge_options):
        a_sum = sum(a_site[i][1] * a_combo[i] for i in range(len(a_site)))
        for b_combo in product(*b_charge_options):
            b_sum = sum(b_site[j][1] * b_combo[j] for j in range(len(b_site)))
            diff = abs((a_sum + b_sum) - target_charge)
            if diff < best_diff:
                best_diff = diff
                best_combo = (a_combo, b_combo)

    a_charges = {a_site[i][0]: best_combo[0][i] for i in range(len(a_site))}
    b_charges = {b_site[j][0]: best_combo[1][j] for j in range(len(b_site))}
    return a_charges, b_charges

# Function to apply the inferred charges and corresponding ionic radii to the dataframe, 
# creating new columns for each A and B site cation's charge and radius
def apply_charge_radius(df_merged):
    for i in range(1, 4):
        df_merged[f"Charge_A{i}"] = None
        df_merged[f"Radius_A{i}"] = None
        df_merged[f"Charge_B{i}"] = None
        df_merged[f"Radius_B{i}"] = None

    for idx, row in df_merged.iterrows():
        a_charges, b_charges = infer_charges(row)

        for i in range(1, 4):
            el_a = row.get(f'A{i}_site_element')
            if pd.notna(el_a) and el_a != "":
                charge_a = a_charges.get(el_a, None)
                radius_a = s_radii.get((el_a, charge_a, 12), None) if charge_a is not None else None
                df_merged.at[idx, f"Charge_A{i}"] = charge_a
                df_merged.at[idx, f"Radius_A{i}"] = radius_a

            el_b = row.get(f'B{i}_site_element')
            if pd.notna(el_b) and el_b != "":
                charge_b = b_charges.get(el_b, None)
                radius_b = s_radii.get((el_b, charge_b, 6), None) if charge_b is not None else None
                df_merged.at[idx, f"Charge_B{i}"] = charge_b
                df_merged.at[idx, f"Radius_B{i}"] = radius_b

    return df_merged

df_merged = apply_charge_radius(df_merged)
# Calculation of the final ionic radii at A site and B site by summing up the weighted average of the ionic radii
# of the individual cations at each site, where the weights are the amount of doping of that cation in its respective
# site.

def calculate_radii(df_merged):
    df_merged["Radius_A_site"] = None
    df_merged["Radius_B_site"] = None

    for idx, row in df_merged.iterrows():
        a_radius_sum = 0.0
        b_radius_sum = 0.0

        for i in range(1, 4):
            el_a = row.get(f'A{i}_site_element')
            st_a = row.get(f'A{i}_site_formula')
            radius_a = row.get(f'Radius_A{i}')
            if pd.notna(el_a) and el_a != "" and pd.notna(radius_a):
                amount_a = float(st_a) if pd.notna(st_a) and st_a != "" else 1.0
                a_radius_sum += amount_a * radius_a

            el_b = row.get(f'B{i}_site_element')
            st_b = row.get(f'B{i}_site_formula')
            radius_b = row.get(f'Radius_B{i}')
            if pd.notna(el_b) and el_b != "" and pd.notna(radius_b):
                amount_b = float(st_b) if pd.notna(st_b) and st_b != "" else 1.0
                b_radius_sum += amount_b * radius_b

        df_merged.at[idx, "Radius_A_site"] = a_radius_sum
        df_merged.at[idx, "Radius_B_site"] = b_radius_sum

    return df_merged

df_merged = calculate_radii(df_merged)
df_merged.tail()

#Calculating the Goldschmidt tolerance factor 

radius_O = 1.40
df_merged["Tolerance_Factor"] = (df_merged["Radius_A_site"] + radius_O) / ((radius_O + df_merged["Radius_B_site"])* np.sqrt(2))
df_merged.head()

#Calculating Size Mismatch
df_merged["Size_Mismatch"] = abs(df_merged["Radius_A_site"] - df_merged["Radius_B_site"])
df_merged.head()

#calculating delta_nom



# Cleaning and parsing the oxygen content from the compound formula
def parse_oxygen_content(formula):

    formula_clean = formula.strip().replace('(hexagonal)', '').replace(' ', '')

    # If the formula contains a pattern indicating oxygen deficiency (like O3-δ, O−δ, or O-d), return 'formula' to indicate that the oxygen content 
    # is not explicitly stated but is known to be deficient.
    if re.search(r'O.*[−\-].*[δd]', formula_clean) or formula_clean.endswith(('O3-δ', 'O−δ', 'O-d')):
        return 'formula'

    # If the formula ends with O3, it indicates a stoichiometric oxygen content of 3, so return 'stoich'.
    if re.search(r'O3\s*$', formula_clean):
        return 'stoich'

    # If the formula ends with O followed by a number (like O2.5), extract that number and return it as the oxygen content.
    match = re.search(r'O(\d+\.?\d*)\s*$', formula_clean)
    if match:
        x = float(match.group(1))
        return x 

    return None

# Calculating the delta_nom value based on the parsed oxygen content and the inferred charges of the cations at A and B sites.
def calculate_delta_nom(row):
    formula = row['Compound Name']
    oxygen_content = parse_oxygen_content(formula)

    # Case 1 : No oxygen deficiency, stoichiometric oxygen content of 3
    if oxygen_content == 'stoich':
        return 0.0
    
    # Case 2 : Oxygen deficiency is explicitly indicated in the formula.
    if isinstance(oxygen_content, float):
        x = oxygen_content

        if 3.0 < x < 9.0:
            x /= 3

        if x > 9.0:
            x /= 7

        return round(3.0 - x, 6) 


    # Case 3 : Oxygen deficiency is not explicitly indicated, but the formula suggests it might be present (e.g., O3-δ).
    n_A = 0
    n_B = 0

    for i in range(1, 4):
        el_a = row.get(f'A{i}_site_element')
        st_a = row.get(f'A{i}_site_formula')
        ch_a = row.get(f'Charge_A{i}')
        if pd.notna(el_a) and el_a != "" and pd.notna(ch_a) and pd.notna(st_a) and st_a != "":
            n_A += float(st_a) * float(ch_a)

        el_b = row.get(f'B{i}_site_element')
        st_b = row.get(f'B{i}_site_formula')
        ch_b = row.get(f'Charge_B{i}')
        if pd.notna(el_b) and el_b != "" and pd.notna(ch_b) and pd.notna(st_b) and st_b != "":
            n_B += float(st_b) * float(ch_b)

        if n_A == 0 and n_B == 0:
            return None

        return round(6.0 - (n_A + n_B) / 2.0, 6)


df_merged["delta_nom"] = df_merged.apply(calculate_delta_nom, axis=1)
df_merged.head()

df_en = pd.read_csv("/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/electronegativity_pubchem.csv")
# Calculating the weighted average electronegativity for the A site and B site cations based on their amounts and 
# the electronegativity values from the PubChem database.

def calculate_weighted_electronegativity(df_merged, df_en):
    df_merged["Electronegativity_A_site"] = None
    df_merged["Electronegativity_B_site"] = None

    for idx, row in df_merged.iterrows():
        a_en_sum = 0.0
        b_en_sum = 0.0

        for i in range(1, 4):
            el_a = row.get(f'A{i}_site_element')
            st_a = row.get(f'A{i}_site_formula')
            if pd.notna(el_a) and el_a != "" and pd.notna(st_a) and st_a != "":
                amount_a = float(st_a)
                en_a = df_en.loc[df_en['Symbol'] == el_a, 'Electronegativity'].values
                if len(en_a) > 0:
                    a_en_sum += amount_a * en_a[0]

            el_b = row.get(f'B{i}_site_element')
            st_b = row.get(f'B{i}_site_formula')
            if pd.notna(el_b) and el_b != "" and pd.notna(st_b) and st_b != "":
                amount_b = float(st_b)
                en_b = df_en.loc[df_en['Symbol'] == el_b, 'Electronegativity'].values
                if len(en_b) > 0:
                    b_en_sum += amount_b * en_b[0]

        df_merged.at[idx, "Electronegativity_A_site"] = a_en_sum
        df_merged.at[idx, "Electronegativity_B_site"] = b_en_sum

    return df_merged

df_merged = calculate_weighted_electronegativity(df_merged, df_en)

# Calculating the electronegativity difference between the B site and Oxygen

df_merged["Electronegativity_Difference_B_O"] = df_merged["Electronegativity_B_site"] - df_en.loc[df_en['Symbol'] == 'O', 'Electronegativity'].values[0]
df_merged.head()

# Calculating n_A and n_B

def calculate_n_A_n_B(row):
    n_A = 0.0
    n_B = 0.0

    for i in range(1, 4):
        el_a = row.get(f'A{i}_site_element')
        st_a = row.get(f'A{i}_site_formula')
        ch_a = row.get(f'Charge_A{i}')
        if pd.notna(el_a) and el_a != "" and pd.notna(ch_a) and pd.notna(st_a) and st_a != "":
            n_A += float(st_a) * float(ch_a)

        el_b = row.get(f'B{i}_site_element')
        st_b = row.get(f'B{i}_site_formula')
        ch_b = row.get(f'Charge_B{i}')
        if pd.notna(el_b) and el_b != "" and pd.notna(ch_b) and pd.notna(st_b) and st_b != "":
            n_B += float(st_b) * float(ch_b)

    return n_A, n_B
df_merged[["n_A", "n_B"]] = df_merged.apply(lambda row: pd.Series(calculate_n_A_n_B(row)), axis=1)
df_merged.head()


#Calculating B site ionic potential

df_merged["B_site_Ionic_Potential"] = df_merged["n_B"] / np.square(df_merged["Radius_B_site"])

df_merged.drop(df_merged[df_merged.Tolerance_Factor < 0.93].index, inplace = True)

print(df_merged.shape)

# Save the final dataframe to a new CSV file
df_merged.to_csv('/Users/neelaksh69/Library/Mobile Documents/com~apple~CloudDocs/Desktop/Programmes/venv/Dissertation/Data Preparation and Preprocessing/final_compounds_1.csv', index=False)





