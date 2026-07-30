import pandas as pd
import numpy as np
import pyomo.environ as am
from pyomo.opt import SolverFactory
from pyomo.environ import value
from pyomo.environ import *
import os
from pyomo.opt import TerminationCondition
from pyomo.contrib.iis import write_iis


# =============================================================================
# I. SELECT SCENARIO AND PARAMETERS
# =============================================================================
location = 'Naples'   # 'Vaasa', 'Vienna', or 'Naples'
CASE = 'C3'           # Options: 'C1' (Apartment), 'C2' (Hospital), 'C3' (Warehouse)
N_HOURS = 8760              

min_ratio_elec = 0.9     # The minimum electrical load ratio is met
min_ratio_H2   = 0.9       # The minimum H2 load ratio is met
max_PV_curtail_ratio = 0.1
SOC_min  = 0.20   # min limit of state of charge of battery [%], DoD = 80%
SOC_ini  = 0.50   # initial state of charge of battery [%]
SOH_ini  = 0.50   # initial SOH of H2 tank [%]


# Cost assumptions (EUR/unit)
COST = {'PV': 1000, 'BAT': 336, 'EL': 1523, 'FC': 2000, 'TANK': 690}

# Efficiency
EFF = {'PV': 0.9, 'EL': 0.63, 'FC': 0.65, 'BAT': 0.95}  # PV: Performance Ratio (PR)

WEIGHT = 1
PENALTY_ELEC = 2  # Charge 2 EUR per kWh electric cut
PENALTY_H2   = 50 # Charge 50 EUR per kg H2 cut
LHV_H2 = 33.33   # Lower Heating Value of H2 [kWh/kg]



# Project financial info
project_life          = 25     # years
discount_rate         = 0.07
om_rate               = 0.05   # 5% of CAPEX per year
battery_replacement_years = [10, 20]
el_replacement_years  = [15]
fc_replacement_years  = [15]
p_H2 = 0             # H2 selling price [EUR/kg]

# Calculate discount factors
pv_factor_annuity = (1 - (1 + discount_rate) ** -project_life) / discount_rate # = 11.65358 
pv_factor_battery = sum((1 + discount_rate) ** -y for y in battery_replacement_years) # = 0.7667
pv_factor_EL      = sum((1 + discount_rate) ** -y for y in el_replacement_years)    # 0.3624
pv_factor_FC      = sum((1 + discount_rate) ** -y for y in fc_replacement_years)    # 0.3624
crf = (discount_rate * (1 + discount_rate) ** project_life) / ((1 + discount_rate) ** project_life - 1) # = 0.0858


def curtailment_penalty_pv(annual_elec_curtail, annual_H2_curtail):
    """Present value of curtailment penalties over project lifetime [EUR]."""
    return (annual_elec_curtail * PENALTY_ELEC + annual_H2_curtail * PENALTY_H2) * pv_factor_annuity


def calc_lcoe_lcoh_energy_allocation(npc, E_elec, H2_fuel, H2_to_fc=0.0, lhv=LHV_H2, crf=crf):
    """
    Energy allocation: split annualized NPC (excluding curtailment penalties) by
    share of final useful energy.

    Final products (no double counting):
      - E_elec  : electricity delivered to load [kWh/yr]
      - H2_fuel : H2 delivered to fuel load [kg/yr]

    npc must already exclude curtailment penalty terms.
    """
    annual_cost = npc * crf
    E_H2_kWh = H2_fuel * lhv
    total_useful = E_elec + E_H2_kWh

    if total_useful <= 0:
        return {
            'LCOE': None, 'LCOH_load': None, 'LCOH_total': None,
            'f_elec': None, 'f_H2': None,
            'annual_cost': annual_cost,
            'cost_elec': None, 'cost_H2': None,
        }

    f_elec = E_elec / total_useful
    f_H2 = E_H2_kWh / total_useful
    cost_elec = annual_cost * f_elec
    cost_H2 = annual_cost * f_H2

    H2_total = H2_fuel + H2_to_fc
    return {
        'LCOE': cost_elec / E_elec if E_elec > 0 else None,
        'LCOH_load': cost_H2 / H2_fuel if H2_fuel > 0 else None,
        'LCOH_total': cost_H2 / H2_fuel if H2_fuel > 0 else None,
        'f_elec': f_elec,
        'f_H2': f_H2,
        'annual_cost': annual_cost,
        'cost_elec': cost_elec,
        'cost_H2': cost_H2,
    }


# =============================================================================
# II. LOAD INPUT DATA FROM CSV (8760 hourly rows)
# =============================================================================


INPUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Input_sample.csv')
df = pd.read_csv(INPUT_CSV)

df = df.head(N_HOURS).reset_index(drop=True)

# Rename load columns to short internal names
df.rename(columns={
    'Case_1_Residential_Elec [kWh]'   : 'C1_Elec',
    'Case_1_Residential_H2toFuel [kg]': 'C1_Fuel',  
    'Case_2_Hospital_Elec [kWh]'    : 'C2_Elec',
    'Case_2_Hospital_H2toFuel [kg]' : 'C2_Fuel',
    'Case_3_Manufacture_Elec [kWh]'   : 'C3_Elec',
    'Case_3_Manufacture_H2toFuel [kg]': 'C3_Fuel',
}, inplace=True)

# Coerce numeric; fill H2 columns (C1 is all-NaN → treat as 0 H2 demand)
numeric_cols = ['C1_Elec', 'C1_Fuel', 'C2_Elec', 'C2_Fuel', 'C3_Elec', 'C3_Fuel']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

df = df.reset_index(drop=True)     # ensure integer index 0 … 8759


# Select irradiance and temperature columns for the chosen location
irr_col  = f'Irradiance_{location}'
temp_col = f'Temp_{location}'

irradiance  = pd.to_numeric(df[irr_col],  errors='coerce').tolist()   # [W/m²]
temperature = pd.to_numeric(df[temp_col], errors='coerce').tolist()   # [°C]

# Load vectors for the chosen CASE
load_elec = df[f'{CASE}_Elec'].tolist()   # [kWh per hour = kW]
load_H2   = df[f'{CASE}_Fuel'].tolist()   # [kg per hour]


# =============================================================================
# III. BUILD MILP MODEL
# =============================================================================

pv_derating = [
    EFF['PV'] * (1 - 0.0026 * (temperature[t] + 0.03125 * irradiance[t] - 25))
    for t in range(N_HOURS)
]

model = am.ConcreteModel()

model.T = am.RangeSet(0, N_HOURS - 1)   # 0 … 8759


## 1 VARIABLES
# =============================================================================

### 1.1 DECISION VARIABLES – Component sizing
model.size_PV   = am.Var(domain=am.NonNegativeReals, bounds=(0.1, None))  # kWp
model.size_Bat  = am.Var(domain=am.NonNegativeReals, bounds=(0.1, None))  # kWh
model.size_EL   = am.Var(domain=am.NonNegativeReals, bounds=(0.1, None))  # kW
model.size_FC   = am.Var(domain=am.NonNegativeReals, bounds=(0.1, None))  # kW
model.size_Tank = am.Var(domain=am.NonNegativeReals, bounds=(0.1, None))  # kg

### 1.2 HOURLY ENERGY FLOW VARIABLES
# PV dispatch
model.PV_load    = am.Var(model.T, within=am.NonNegativeReals)  # PV → electric load [kW]
model.PV_bat     = am.Var(model.T, within=am.NonNegativeReals)  # PV → battery charging [kW]
model.PV_elec    = am.Var(model.T, within=am.NonNegativeReals)  # PV → electrolyser [kW]
model.PV_curtail = am.Var(model.T, within=am.NonNegativeReals)  # PV curtailed [kW]

# Battery
model.P_bat_dis  = am.Var(model.T, domain=am.NonNegativeReals)  # Battery discharge [kW]

# H2 system
model.H2tank_FC   = am.Var(model.T, domain=am.NonNegativeReals)  # H2 to fuel cell [kg]
model.H2tank_fuel = am.Var(model.T, domain=am.NonNegativeReals)  # H2 to vehicle/fuel load [kg]

# Fuel cell
model.P_FC_out = am.Var(model.T, domain=am.NonNegativeReals)  # FC output power [kW]

# Load curtailment
model.Elec_curtail = am.Var(model.T, within=am.NonNegativeReals)  # Unserved electric load [kWh]
model.H2_curtail   = am.Var(model.T, within=am.NonNegativeReals)  # Unserved H2 load [kg]

### 1.3 HOURLY OPERATION / INTERMEDIATE VARIABLES
model.PV_total      = am.Var(model.T, domain=am.NonNegativeReals)  # Total PV generation [kW]


model.H2_prod = am.Var(model.T, domain=am.NonNegativeReals)  # H2 production [kg]

model.SOC = am.Var(model.T, domain=am.NonNegativeReals)  # Battery SOC [kWh]
model.SOH = am.Var(model.T, domain=am.NonNegativeReals)  # H2 tank state of hydrogen [kg]


## 2 CONSTRAINTS
# =============================================================================

### 2.1 ELECTRIC LOAD BALANCE
def elec_balance_rule(model, t):
    return (model.PV_load[t] + model.P_bat_dis[t] + model.P_FC_out[t]
            + model.Elec_curtail[t] == load_elec[t])
model.elec_balance = am.Constraint(model.T, rule=elec_balance_rule)

### 2.2 H2 LOAD BALANCE
def H2_balance_rule(model, t):
    return model.H2tank_fuel[t] + model.H2_curtail[t] == load_H2[t]
model.H2_balance = am.Constraint(model.T, rule=H2_balance_rule)

### 2.3 PV GENERATION

# 2.3.1 Total PV output
def PV_total_rule(model, t):
    return model.PV_total[t] == model.size_PV * (irradiance[t] / 1000.0) * pv_derating[t]
model.PV_total_con = am.Constraint(model.T, rule=PV_total_rule)

# 2.3.2 PV power balance (dispatch to all sinks)
def PV_balance_rule(model, t):
    return model.PV_total[t] == (model.PV_load[t] + model.PV_bat[t]
                                 + model.PV_elec[t] + model.PV_curtail[t])
model.PV_balance_con = am.Constraint(model.T, rule=PV_balance_rule)

### 2.4 FLEXIBLE EMS: Physical-bound constraints (replaces rule-based Big-M dispatch)
model.dispatch = am.ConstraintList()
for t in model.T:

    # ── PV: can only serve load up to actual demand ───────────────────────────
    model.dispatch.add(model.PV_load[t] <= load_elec[t])

    # ── Battery charging: limited by remaining SOC space (incl. efficiency) ─
    model.dispatch.add(model.PV_bat[t] <= (model.size_Bat - model.SOC[t]) / EFF['BAT'])

    # ── Battery discharging: limited by energy above DoD ─────────────────────
    model.dispatch.add(model.P_bat_dis[t] <= (model.SOC[t] - SOC_min * model.size_Bat) * EFF['BAT'])

    # ── Fuel cell: rated capacity ─────────────────────────────────────────────
    model.dispatch.add(model.P_FC_out[t] <= model.size_FC)
    
    # ── Fuel cell: available H2 in tank ──────────────────────────────────────
    model.dispatch.add(model.P_FC_out[t] <= model.SOH[t] * EFF['FC'] * LHV_H2)

    # ── Electrolyser: rated capacity ──────────────────────────────────────────
    model.dispatch.add(model.PV_elec[t] <= model.size_EL)
    
    # ── Electrolyser: remaining tank capacity ─────────────────────────────────
    model.dispatch.add(model.PV_elec[t] <= (model.size_Tank - model.SOH[t]) * LHV_H2 / EFF['EL'])



### 2.5 SOC BALANCE (battery)
def battery_soc_rule(model, t):
    if t == 0:
        return model.SOC[t] == SOC_ini * model.size_Bat
    return model.SOC[t] == (model.SOC[t-1]
                            + model.PV_bat[t-1] * EFF['BAT']
                            - model.P_bat_dis[t-1] / EFF['BAT'])
model.soc_balance = am.Constraint(model.T, rule=battery_soc_rule)

def soc_lower_limit_rule(model, t):
    return model.SOC[t] >= SOC_min * model.size_Bat
model.soc_lower_limit = am.Constraint(model.T, rule=soc_lower_limit_rule)


def soc_cyclic_lower_rule(model):
    return model.SOC[N_HOURS - 1] >= (SOC_ini - 0.05) * model.size_Bat
model.soc_cyclic_lower = am.Constraint(rule=soc_cyclic_lower_rule)

def soc_cyclic_upper_rule(model):
    return model.SOC[N_HOURS - 1] <= (SOC_ini + 0.05) * model.size_Bat
model.soc_cyclic_upper = am.Constraint(rule=soc_cyclic_upper_rule)


### 2.6 SOH BALANCE (H2 tank)
def h2tank_balance_rule(model, t):
    if t == 0:
        return model.SOH[t] == SOH_ini * model.size_Tank
    return model.SOH[t] == (model.SOH[t-1]
                            + model.H2_prod[t-1]
                            - model.H2tank_FC[t-1]
                            - model.H2tank_fuel[t-1])
model.h2tank_balance = am.Constraint(model.T, rule=h2tank_balance_rule)

def soh_cyclic_lower_rule(model):
    return model.SOH[N_HOURS - 1] >= max(0, SOH_ini - 0.05) * model.size_Tank
model.soh_cyclic_lower = am.Constraint(rule=soh_cyclic_lower_rule)

def soh_cyclic_upper_rule(model):
    return model.SOH[N_HOURS - 1] <= min(1.0, SOH_ini + 0.05) * model.size_Tank
model.soh_cyclic_upper = am.Constraint(rule=soh_cyclic_upper_rule)

def tank_limit_rule(model, t):
    return model.SOH[t] <= model.size_Tank
model.tank_cap = am.Constraint(model.T, rule=tank_limit_rule)


### 2.7 COMPONENT PHYSICS
def h2_production_rule(model, t):
    return model.H2_prod[t] == model.PV_elec[t] * EFF['EL'] / LHV_H2
model.h2_production = am.Constraint(model.T, rule=h2_production_rule)

def fc_power_rule(model, t):
    return model.P_FC_out[t] == model.H2tank_FC[t] * EFF['FC'] * LHV_H2
model.FC_power_con = am.Constraint(model.T, rule=fc_power_rule)

def h2_fuel_demand_rule(model, t):
    return model.H2tank_fuel[t] <= load_H2[t]
model.h2_fuel_demand_con = am.Constraint(model.T, rule=h2_fuel_demand_rule)


### 2.8 LOAD FULFILMENT RATIOS (whole year)

# 1. LPSP: Total electric cut for the whole year
def global_Elec_curtailment_rule(model):
    total_elec_curtail = sum(model.Elec_curtail[t] for t in model.T)
    total_elec_demand = sum(load_elec[t] for t in model.T)
    # Nếu total_elec_demand = 0 (như bài test trước), ràng buộc này tự động đúng
    if total_elec_demand == 0:
        return Constraint.Skip 
    return total_elec_curtail <= (1 - min_ratio_elec) * total_elec_demand

model.global_elec_curtail_con = am.Constraint(rule=global_Elec_curtailment_rule)


# 2. Total H2 cut for the whole year
def global_H2_curtailment_rule(model):
    total_H2_curtail = sum(model.H2_curtail[t] for t in model.T)
    total_H2_demand = sum(load_H2[t] for t in model.T)
    if total_H2_demand == 0:
        return Constraint.Skip
    return total_H2_curtail <= (1 - min_ratio_H2) * total_H2_demand

model.global_H2_curtail_con = am.Constraint(rule=global_H2_curtailment_rule)



### 2.11 PV CURTAILMENT LIMIT
def PV_curtail_limit_rule(model, t):
    return model.PV_curtail[t] <= max_PV_curtail_ratio * model.PV_total[t]
model.PV_curtail_limit = am.Constraint(model.T, rule=PV_curtail_limit_rule)



## 3 OBJECTIVE FUNCTION: Minimise NPC over project lifetime
# =============================================================================
def objective_rule(model):
    # 1. CAPEX
    capex    = (model.size_PV * COST['PV'] + model.size_Bat * COST['BAT']
                + model.size_EL * COST['EL'] + model.size_FC * COST['FC']
                + model.size_Tank * COST['TANK'])
    
    # 2. OPEX
    opex                = capex * om_rate * pv_factor_annuity
    
    # 3. Replacement cost
    battery_replacement = model.size_Bat * COST['BAT'] * pv_factor_battery
    el_replacement      = 0.3 * model.size_EL * COST['EL'] * pv_factor_EL
    fc_replacement      = 0.3 * model.size_FC * COST['FC'] * pv_factor_FC
    
    # 4. Revenue from selling H2 (if any)
    H2_sold             = sum(model.H2tank_fuel[t] for t in model.T)
    revenue_H2          = p_H2 * H2_sold * pv_factor_annuity
    
    # 5. Penalty cost for load cut (H2 & Electric)
    # Total load cut in 1 year
    annual_elec_curtail = sum(model.Elec_curtail[t] for t in model.T)
    annual_H2_curtail   = sum(model.H2_curtail[t] for t in model.T)
    
    # Penalty cost total
    curtailment_penalty = (annual_elec_curtail * PENALTY_ELEC + annual_H2_curtail * PENALTY_H2) * pv_factor_annuity

    # NPC
    return capex + opex + battery_replacement + el_replacement + fc_replacement + curtailment_penalty - revenue_H2

model.objective = am.Objective(rule=objective_rule, sense=am.minimize)


# =============================================================================
# IV. SOLVE
# =============================================================================
model.capex      = am.Expression(expr=0)
model.opex       = am.Expression(expr=0)
model.replacement = am.Expression(expr=0)
model.revenue_H2 = am.Expression(expr=0)

E_load_total = sum(df.loc[t, f'{CASE}_Elec'] for t in model.T) * WEIGHT

solver = SolverFactory('gurobi')

# ── Solver options ────────────────────────────────────────────────────────────
solver.options['MIPGap']   = 1e-4    
solver.options['TimeLimit'] = 28800  # 8 hours hard wall (safety net for Puhti job limit)
solver.options['Threads']  = int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
#   Reads thread count from SLURM environment on Puhti; falls back to 8 on local machine.

results = solver.solve(model, warmstart=False, tee=False)

# =============================================================================
# V. POST-PROCESSING & OUTPUT
# =============================================================================
if results.solver.termination_condition == am.TerminationCondition.optimal:

    # Update expression values
    model.capex.expr = (model.size_PV * COST['PV'] + model.size_Bat * COST['BAT']
                        + model.size_EL * COST['EL'] + model.size_FC * COST['FC']
                        + model.size_Tank * COST['TANK'])
    model.opex.expr        = model.capex * om_rate * pv_factor_annuity
    model.replacement.expr = (model.size_Bat * COST['BAT'] * pv_factor_battery
                               + 0.3 * model.size_EL * COST['EL'] * pv_factor_EL
                               + 0.3 * model.size_FC * COST['FC'] * pv_factor_FC)
    model.revenue_H2.expr  = p_H2 * sum(model.H2tank_fuel[t] for t in model.T) * pv_factor_annuity

    # Annual energy / H2 totals (WEIGHT=1 for 8760 h simulation)
    E_elec_supplied = sum(value(model.PV_load[t]) + value(model.P_FC_out[t])
                          + value(model.P_bat_dis[t]) for t in model.T) * WEIGHT
    E_loss_total    = sum(value(model.Elec_curtail[t]) for t in model.T) * WEIGHT
    H2_loss_total   = sum(value(model.H2_curtail[t]) for t in model.T) * WEIGHT
    H2_fuel_total   = sum(value(model.H2tank_fuel[t]) for t in model.T) * WEIGHT
    H2_to_FC        = sum(value(model.H2tank_FC[t]) for t in model.T) * WEIGHT
    H2_produced     = sum(value(model.H2_prod[t]) for t in model.T) * WEIGHT

    alloc = calc_lcoe_lcoh_energy_allocation(
        value(model.objective), E_elec_supplied, H2_fuel_total, H2_to_FC)
    LCOE = alloc['LCOE']
    LCOH_load = alloc['LCOH_load']
    LCOH_total = alloc['LCOH_total']
    f_elec = alloc['f_elec']
    f_H2 = alloc['f_H2']

    LPSP = E_loss_total * 100 / E_load_total   # % 
    LOLE = sum(1 for t in model.T if value(model.Elec_curtail[t]) > 1e-2) * 100 /8760 # % 

    # ── Print summary ────────────────────────────────────────────────────────
    print(f"--- {location} - {CASE} ---")
    print(f"NPC:   {value(model.objective):.0f} EUR")
    print(f"CAPEX: {value(model.capex):.0f} EUR")
    if LCOE is not None: print(f"LCOE:  {LCOE:.2f} EUR/kWh  (f_elec={f_elec:.1%})")
    else:                print("LCOE:  N/A (no electricity supplied)")
    if LCOH_load is not None: print(f"LCOH_load:  {LCOH_load:.2f} EUR/kg H2  (f_H2={f_H2:.1%})")
    else:                     print("LCOH_load:  N/A (no H2 fuel supplied)")
    if LCOH_total is not None: print(f"LCOH_total: {LCOH_total:.2f} EUR/kg H2")
    else:                      print("LCOH_total: N/A")
    print(f"  E_elec={E_elec_supplied:.0f} kWh | H2_fuel={H2_fuel_total:.0f} kg | "
          f"H2→FC={H2_to_FC:.0f} kg | H2_prod={H2_produced:.0f} kg")
    print(f"  Check (excl. penalty): LCOE×E + LCOH_load×H2_fuel ≈ {alloc['annual_cost']:.0f} EUR/yr")
    print(f"LPSP:  {LPSP:.2f} %")
    print(f"LOLE:  {LOLE:.2f} %")
    print(f"\nPV:      {value(model.size_PV):.1f} kWp")
    print(f"Battery: {value(model.size_Bat):.1f} kWh")
    print(f"EL:      {value(model.size_EL):.1f} kW")
    print(f"FC:      {value(model.size_FC):.1f} kW")
    print(f"H2 tank: {value(model.size_Tank):.1f} kg")

    # ── Hourly results DataFrame ─────────────────────────────────────────────
    results_operating = pd.DataFrame({
        'Hour'       : list(range(N_HOURS)),
        'Month'      : df['Month'].values,
        'Irradiance' : irradiance,
        'T_amb'      : temperature,
        'El_Load'    : load_elec,
        'H2_Load'    : load_H2,
        'PV_total'   : [value(model.PV_total[t])    for t in model.T],
        'PV_to_load' : [value(model.PV_load[t])     for t in model.T],
        'PV_bat'     : [value(model.PV_bat[t])      for t in model.T],
        'PV_elec'    : [value(model.PV_elec[t])     for t in model.T],
        'PV_curtail' : [value(model.PV_curtail[t])  for t in model.T],
        'P_bat_dis'  : [value(model.P_bat_dis[t])   for t in model.T],
        'SOC'        : [value(model.SOC[t])          for t in model.T],
        'H2_produce' : [value(model.H2_prod[t])     for t in model.T],
        'H2tank_FC'  : [value(model.H2tank_FC[t])   for t in model.T],
        'H2tank_fuel': [value(model.H2tank_fuel[t]) for t in model.T],
        'P_FC_out'   : [value(model.P_FC_out[t])    for t in model.T],
        'SOH'        : [value(model.SOH[t])          for t in model.T],
        'Elec_curtail': [value(model.Elec_curtail[t]) for t in model.T],
        'H2_curtail' : [value(model.H2_curtail[t])  for t in model.T],
    })


#     #── Export to Excel ──────────────────────────────────────────────────────

    from pathlib import Path

    output_folder = Path(__file__).resolve().parent

    base = f'LCOH_Result_{location}_{CASE}'
    ext  = '.xlsx'

    i = 0
    while True:
        fname = f"{base}{ext}" if i == 0 else f"{base}_{i}{ext}"
        output_file = output_folder / fname
        if not output_file.exists():
            break
        i += 1

    df_sizing = pd.DataFrame({
        'Parameter': ['PV_kWp','Bat_kWh','EL_kW','FC_kW','Tank_kg',
                    'NPC','CAPEX','','LPSP','LCOE','LCOH_load','LCOH_total','LOLE'],
        'Value': [value(model.size_PV), value(model.size_Bat), value(model.size_EL),
                value(model.size_FC), value(model.size_Tank),
                value(model.objective), value(model.capex),
                '', LPSP, LCOE, LCOH_load, LCOH_total, LOLE],
    })

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df_sizing.to_excel(writer, sheet_name='Results', index=False, startrow=0)
        results_operating.to_excel(writer, sheet_name='Results', index=False, startrow=15)

    print(f"Results saved to: {output_file}")

    # ── Budget-loop analysis (Pareto front around optimal NPC) ─────────────
    BUDGET_CAP = value(model.capex) * (1 + 1e-6)
    solver.options['MIPGap'] = 1e-4   
    model.BUDGET_CAP = am.Param(initialize=BUDGET_CAP, mutable=True)

    def budget_limit_rule(model):
        return (model.size_PV * COST['PV'] + model.size_Bat * COST['BAT']
                + model.size_EL * COST['EL'] + model.size_FC * COST['FC']
                + model.size_Tank * COST['TANK']) <= model.BUDGET_CAP
    model.budget_con = am.Constraint(rule=budget_limit_rule)

    budget_factors = np.arange(0.70, 1.001, 0.01)
    results_budget_sweep = []

    for factor in budget_factors:
        model.BUDGET_CAP.value = BUDGET_CAP * factor
        res = solver.solve(model, warmstart=True, tee=False)
        #   warmstart=True reuses previous solution as starting point → faster per iteration

        if res.solver.termination_condition != am.TerminationCondition.optimal:
            continue

        E_sup  = sum(value(model.PV_load[t]) + value(model.P_FC_out[t])
                     + value(model.P_bat_dis[t]) for t in model.T) * WEIGHT
        E_loss = sum(value(model.Elec_curtail[t]) for t in model.T) * WEIGHT
        H2_loss = sum(value(model.H2_curtail[t]) for t in model.T) * WEIGHT
        LOLE = sum(1 for t in model.T if value(model.Elec_curtail[t]) > 1e-2) * 100 /8760
        H2_f   = sum(value(model.H2tank_fuel[t]) for t in model.T) * WEIGHT
        H2_fc  = sum(value(model.H2tank_FC[t]) for t in model.T) * WEIGHT

        penalty_sw = curtailment_penalty_pv(E_loss, H2_loss)
        alloc_sw = calc_lcoe_lcoh_energy_allocation(
            value(model.objective) , E_sup, H2_f, H2_fc)
        lpsp_sw   = E_loss * 100 / E_load_total

        results_budget_sweep.append({
            'BUDGET_CAP': value(model.BUDGET_CAP),
            'BUDGET_factor': factor,
            'NPC'    : value(model.objective),
            'PV'     : value(model.size_PV),
            'BAT'    : value(model.size_Bat),
            'EL'     : value(model.size_EL),
            'FC'     : value(model.size_FC),
            'TANK'   : value(model.size_Tank),
            'LCOE'   : alloc_sw['LCOE'],
            'LCOH_load' : alloc_sw['LCOH_load'],
            'LCOH_total': alloc_sw['LCOH_total'],
            'LPSP'   : lpsp_sw,
            'LOLE'   : LOLE,
        })

    df_budget = pd.DataFrame(results_budget_sweep)
    print("\n--- BUDGET SWEEP ---")
    print(df_budget.to_string(index=False))

    # ── Save budget sweep results to Excel ───────────────────────────────────
    if results_budget_sweep:
        with pd.ExcelWriter(output_file, engine='openpyxl', mode='a',
                            if_sheet_exists='replace') as writer:
            df_budget.to_excel(writer, sheet_name='Budget_Sweep', index=False)
        print(f"Budget sweep saved to: {output_file} (sheet: Budget_Sweep)")


else:
    print(f"[!] Solver status: {results.solver.termination_condition}")
    print("    Model is infeasible or solver did not find an optimal solution.")