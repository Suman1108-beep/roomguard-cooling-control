"""EnergyPlus example plant with measured presence driving People heat gains."""
from pathlib import Path
import copy, json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ZONES=[f"SPACE{i}-1" for i in range(1,6)]
ELECTRIC_METERS=["Cooling:Electricity","Heating:Electricity","Fans:Electricity","Pumps:Electricity"]

def prepare_model(out, start, end):
    base = ROOT/'data/building/5ZoneAirCooled.epJSON'
    d = json.loads(base.read_text())
    design = json.loads((ROOT/'data/building/melbourne_design_days.epJSON').read_text())
    d['Site:Location'] = design['Site:Location']
    names = ['MELBOURNE Ann Clg 1% Condns DB=>MWB','MELBOURNE Ann Htg 99% Condns DB']
    d['SizingPeriod:DesignDay'] = {k:design['SizingPeriod:DesignDay'][k] for k in names}
    d.pop('RunPeriodControl:DaylightSavingTime',None)
    d['RunPeriod']={'Measured occupancy pilot':{
        'begin_month':start.month,'begin_day_of_month':start.day,'begin_year':start.year,
        'end_month':(end-pd.Timedelta(days=1)).month,'end_day_of_month':(end-pd.Timedelta(days=1)).day,'end_year':end.year,
        'day_of_week_for_start_day':start.day_name(),
        'use_weather_file_daylight_saving_period':'No',
        'use_weather_file_holidays_and_special_days':'No',
        'apply_weekend_holiday_rule':'No',
        'use_weather_file_rain_indicators':'Yes','use_weather_file_snow_indicators':'Yes'}}
    d['Timestep']={'Timestep 1':{'number_of_timesteps_per_hour':12}}
    constants=d.setdefault('Schedule:Constant',{})
    for name,value,kind in [('Pilot Work Efficiency',0.,'Fraction'),
                            ('Pilot Clothing',.5,'Any Number'),('Pilot Air Speed',.1,'Any Number')]:
        constants[name]={'hourly_value':value,'schedule_type_limits_name':kind}
    for i,zone in enumerate(ZONES,1):
        occ=f'Presence room {i}'
        constants[occ]={'hourly_value':1.,'schedule_type_limits_name':'Fraction'}
        # A dedicated cooling schedule permits a separate command per zone.
        cool=f'Cooling room {i}'
        d['Schedule:Compact'][cool]=copy.deepcopy(d['Schedule:Compact']['Clg-SetP-Sch'])
        p=d['People'][zone+' People 1']
        p.update(number_of_people_schedule_name=occ,
                 thermal_comfort_model_1_type='Fanger',
                 mean_radiant_temperature_calculation_type='EnclosureAveraged',
                 work_efficiency_schedule_name='Pilot Work Efficiency',
                 clothing_insulation_calculation_method='ClothingInsulationSchedule',
                 clothing_insulation_schedule_name='Pilot Clothing',
                 air_velocity_schedule_name='Pilot Air Speed')
        dual=f'Dual room {i}';single=f'Cooling setpoint room {i}'
        d['ThermostatSetpoint:DualSetpoint'][dual]={
            'cooling_setpoint_temperature_schedule_name':cool,
            'heating_setpoint_temperature_schedule_name':'Htg-SetP-Sch'}
        d['ThermostatSetpoint:SingleCooling'][single]={'setpoint_temperature_schedule_name':cool}
        d['ZoneControl:Thermostat'][zone+' Control'].update(control_1_name=single,control_3_name=dual)
    variables=['Zone Mean Air Temperature','Zone Mean Radiant Temperature',
               'Zone Air Relative Humidity','Zone People Occupant Count',
               'Zone People Sensible Heating Rate','Zone Thermostat Cooling Setpoint Temperature',
               'Zone Air System Sensible Cooling Rate','Zone Air System Sensible Heating Rate',
               'Zone Thermal Comfort Fanger Model PMV','Zone Thermal Comfort Fanger Model PPD',
               'Site Outdoor Air Drybulb Temperature','Site Direct Solar Radiation Rate per Area']
    d['Output:Variable']={f'Pilot variable {i}':{'key_value':'*','variable_name':v,'reporting_frequency':'Timestep'}
                          for i,v in enumerate(variables)}
    d['Output:Meter']={v:{'key_name':v,'reporting_frequency':'Timestep'} for v in ELECTRIC_METERS+['Heating:NaturalGas','Electricity:Facility']}
    d['OutputControl:Files']={'OutputControl:Files 1':{'output_csv':'Yes','output_mtr':'Yes','output_eso':'Yes'}}
    d['Output:Diagnostics']={'Output:Diagnostics 1':{'diagnostics':[{'key_1':'DisplayExtraWarnings'}]}}
    # Extra diagnostics use a version-specific schema; the ordinary engine log
    # already reports warnings, so leave this optional object out of the pilot.
    d.pop('Output:Diagnostics')
    out.mkdir(parents=True,exist_ok=True)
    path=out/'building.epJSON';path.write_text(json.dumps(d,indent=2))
    return path

