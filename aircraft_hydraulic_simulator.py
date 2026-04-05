"""
Aircraft Hydraulic System Safety Simulation
==========================================

A comprehensive simulation to analyze the safest configuration for hydraulic line junctions
in aircraft, considering structural stress, vibration, accessibility, and failure modes.

Author: AI Assistant
Date: 2026-04-05
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

@dataclass
class EnvironmentalConditions:
    """Environmental conditions affecting the aircraft"""
    wind_speed: float = 50.0  # knots
    turbulence_intensity: float = 3.0  # scale 0-10
    g_force: float = 2.5  # g's
    temperature: float = -40.0  # Celsius (cruise altitude)
    altitude: float = 35000.0  # feet

@dataclass
class AircraftParameters:
    """Aircraft-specific parameters"""
    size_category: int = 3  # 1=small, 2=regional, 3=medium, 4=large, 5=jumbo
    wing_span: float = 35.0  # meters
    fuselage_length: float = 40.0  # meters
    max_weight: float = 70000.0  # kg
    cruise_speed: float = 450.0  # knots

@dataclass
class HydraulicSystemSpec:
    """Hydraulic system specifications"""
    operating_pressure: float = 3000.0  # psi
    redundancy_level: int = 2  # 1=single, 2=dual, 3=triple, 4=quad
    flow_rate: float = 25.0  # gallons per minute
    system_criticality: str = "primary"  # primary, secondary, auxiliary

@dataclass
class JunctionLocation:
    """Represents a potential hydraulic junction location"""
    name: str
    x_position: float  # normalized position along fuselage (0-1)
    y_position: float  # normalized position vertical (-1 to 1)
    z_position: float  # normalized position lateral (-1 to 1)
    
    # Structural characteristics
    base_stress_factor: float = 0.0
    vibration_susceptibility: float = 0.0
    accessibility_rating: float = 0.0  # 0-1, higher is better
    structural_integrity: float = 0.0  # 0-1, higher is better
    
    # Environmental exposure
    temperature_variation: float = 0.0
    pressure_differential: float = 0.0
    
    # Maintenance factors
    inspection_difficulty: float = 0.0  # 0-1, higher is more difficult
    repair_complexity: float = 0.0  # 0-1, higher is more complex

class AircraftHydraulicSimulator:
    """Main simulation class for aircraft hydraulic system analysis"""
    
    def __init__(self):
        self.locations = self._initialize_locations()
        self.simulation_results = {}
        
    def _initialize_locations(self) -> Dict[str, JunctionLocation]:
        """Initialize predefined aircraft locations with their characteristics"""
        locations = {
            'wing_root': JunctionLocation(
                name="Wing Root",
                x_position=0.3, y_position=0.0, z_position=0.0,
                base_stress_factor=0.2,
                vibration_susceptibility=0.1,
                accessibility_rating=0.9,
                structural_integrity=0.95,
                temperature_variation=0.3,
                pressure_differential=0.2,
                inspection_difficulty=0.2,
                repair_complexity=0.3
            ),
            'center_fuselage': JunctionLocation(
                name="Center Fuselage",
                x_position=0.4, y_position=0.0, z_position=0.0,
                base_stress_factor=0.15,
                vibration_susceptibility=0.05,
                accessibility_rating=0.95,
                structural_integrity=0.98,
                temperature_variation=0.1,
                pressure_differential=0.1,
                inspection_difficulty=0.1,
                repair_complexity=0.2
            ),
            'wing_mid_span': JunctionLocation(
                name="Wing Mid-Span",
                x_position=0.3, y_position=0.0, z_position=0.6,
                base_stress_factor=0.4,
                vibration_susceptibility=0.3,
                accessibility_rating=0.6,
                structural_integrity=0.8,
                temperature_variation=0.5,
                pressure_differential=0.4,
                inspection_difficulty=0.6,
                repair_complexity=0.7
            ),
            'wing_tip': JunctionLocation(
                name="Wing Tip",
                x_position=0.3, y_position=0.0, z_position=1.0,
                base_stress_factor=0.8,
                vibration_susceptibility=0.7,
                accessibility_rating=0.3,
                structural_integrity=0.5,
                temperature_variation=0.8,
                pressure_differential=0.7,
                inspection_difficulty=0.9,
                repair_complexity=0.9
            ),
            'vertical_fin_tip': JunctionLocation(
                name="Vertical Fin Tip",
                x_position=0.8, y_position=0.8, z_position=0.0,
                base_stress_factor=0.9,
                vibration_susceptibility=0.9,
                accessibility_rating=0.1,
                structural_integrity=0.3,
                temperature_variation=0.9,
                pressure_differential=0.8,
                inspection_difficulty=1.0,
                repair_complexity=1.0
            ),
            'tail_section': JunctionLocation(
                name="Tail Section",
                x_position=0.8, y_position=0.0, z_position=0.0,
                base_stress_factor=0.5,
                vibration_susceptibility=0.4,
                accessibility_rating=0.7,
                structural_integrity=0.7,
                temperature_variation=0.4,
                pressure_differential=0.3,
                inspection_difficulty=0.5,
                repair_complexity=0.6
            ),
            'nose_section': JunctionLocation(
                name="Nose Section",
                x_position=0.05, y_position=0.0, z_position=0.0,
                base_stress_factor=0.3,
                vibration_susceptibility=0.2,
                accessibility_rating=0.8,
                structural_integrity=0.85,
                temperature_variation=0.2,
                pressure_differential=0.15,
                inspection_difficulty=0.3,
                repair_complexity=0.4
            )
        }
        return locations
    
    def calculate_stress_factors(self, location: JunctionLocation, 
                               env_conditions: EnvironmentalConditions,
                               aircraft_params: AircraftParameters) -> Dict[str, float]:
        """Calculate various stress factors for a given location"""
        
        # Wind-induced stress
        wind_stress = (env_conditions.wind_speed / 100.0) * location.vibration_susceptibility
        
        # Turbulence stress
        turbulence_stress = (env_conditions.turbulence_intensity / 10.0) * location.vibration_susceptibility
        
        # G-force stress
        gforce_stress = env_conditions.g_force * location.base_stress_factor
        
        # Aircraft size factor (larger aircraft = more flex)
        size_factor = 1.0 + (aircraft_params.size_category - 3) * 0.2
        
        # Temperature stress (thermal expansion/contraction)
        temp_stress = abs(env_conditions.temperature + 20) / 80.0 * location.temperature_variation
        
        # Composite stress calculation
        total_stress = (location.base_stress_factor + 
                       wind_stress + 
                       turbulence_stress + 
                       gforce_stress + 
                       temp_stress) * size_factor
        
        return {
            'wind_stress': wind_stress,
            'turbulence_stress': turbulence_stress,
            'gforce_stress': gforce_stress,
            'temp_stress': temp_stress,
            'size_factor': size_factor,
            'total_stress': total_stress
        }
    
    def calculate_vibration_analysis(self, location: JunctionLocation,
                                   env_conditions: EnvironmentalConditions,
                                   aircraft_params: AircraftParameters) -> Dict[str, float]:
        """Analyze vibration characteristics at the location"""
        
        # Natural frequency estimation (simplified)
        # Wing locations have lower natural frequencies
        if 'wing' in location.name.lower():
            natural_freq = 5.0 - location.z_position * 3.0  # Hz
        elif 'fin' in location.name.lower():
            natural_freq = 8.0 - location.y_position * 5.0
        else:
            natural_freq = 12.0  # Fuselage is stiffer
        
        # Excitation frequency from engines and airflow
        engine_freq = aircraft_params.cruise_speed / 60.0 * 2.0  # Simplified
        
        # Resonance risk (higher when frequencies match)
        freq_ratio = engine_freq / natural_freq
        resonance_risk = np.exp(-(freq_ratio - 1.0)**2 / 0.1)
        
        # Vibration amplitude
        base_vibration = location.vibration_susceptibility
        wind_amplification = 1.0 + env_conditions.wind_speed / 200.0
        turbulence_amplification = 1.0 + env_conditions.turbulence_intensity / 10.0
        
        vibration_amplitude = base_vibration * wind_amplification * turbulence_amplification
        
        return {
            'natural_frequency': natural_freq,
            'excitation_frequency': engine_freq,
            'resonance_risk': resonance_risk,
            'vibration_amplitude': vibration_amplitude
        }
    
    def calculate_failure_probability(self, location: JunctionLocation,
                                    stress_factors: Dict[str, float],
                                    hydraulic_spec: HydraulicSystemSpec,
                                    time_hours: float = 1000.0) -> Dict[str, float]:
        """Calculate failure probability using reliability engineering principles"""
        
        # Base failure rate (failures per million hours)
        base_failure_rate = 10.0  # Conservative estimate for hydraulic components
        
        # Stress acceleration factors
        stress_acceleration = 1.0 + stress_factors['total_stress'] * 5.0
        
        # Pressure stress factor
        pressure_factor = (hydraulic_spec.operating_pressure / 3000.0) ** 2
        
        # Environmental factors
        temp_factor = 1.0 + location.temperature_variation * 0.5
        vibration_factor = 1.0 + location.vibration_susceptibility * 2.0
        
        # Maintenance factor (poor accessibility increases failure rate)
        maintenance_factor = 1.0 + location.inspection_difficulty * 1.5
        
        # Calculate accelerated failure rate
        accelerated_rate = (base_failure_rate * stress_acceleration * 
                          pressure_factor * temp_factor * 
                          vibration_factor * maintenance_factor)
        
        # Redundancy benefit
        redundancy_factor = 1.0 / (hydraulic_spec.redundancy_level ** 2)
        
        # System criticality multiplier
        criticality_multiplier = {
            'primary': 1.0,
            'secondary': 0.5,
            'auxiliary': 0.2
        }.get(hydraulic_spec.system_criticality, 1.0)
        
        # Final failure probability
        failure_prob = (accelerated_rate * time_hours / 1e6 * 
                       redundancy_factor * criticality_multiplier)
        
        return {
            'base_failure_rate': base_failure_rate,
            'accelerated_rate': accelerated_rate,
            'redundancy_factor': redundancy_factor,
            'failure_probability': failure_prob,
            'mtbf_hours': 1e6 / accelerated_rate if accelerated_rate > 0 else float('inf')
        }
    
    def calculate_safety_score(self, location: JunctionLocation,
                             stress_factors: Dict[str, float],
                             vibration_data: Dict[str, float],
                             failure_data: Dict[str, float]) -> float:
        """Calculate overall safety score (0-100, higher is better)"""
        
        # Component scores (0-100)
        structural_score = (1.0 - stress_factors['total_stress']) * 100
        structural_score = max(0, min(100, structural_score))
        
        vibration_score = (1.0 - vibration_data['vibration_amplitude']) * 100
        vibration_score = max(0, min(100, vibration_score))
        
        accessibility_score = location.accessibility_rating * 100
        
        integrity_score = location.structural_integrity * 100
        
        reliability_score = max(0, 100 - failure_data['failure_probability'] * 1000)
        
        # Weighted average
        weights = {
            'structural': 0.25,
            'vibration': 0.20,
            'accessibility': 0.15,
            'integrity': 0.25,
            'reliability': 0.15
        }
        
        safety_score = (weights['structural'] * structural_score +
                       weights['vibration'] * vibration_score +
                       weights['accessibility'] * accessibility_score +
                       weights['integrity'] * integrity_score +
                       weights['reliability'] * reliability_score)
        
        return safety_score
    
    def run_simulation(self, env_conditions: EnvironmentalConditions,
                      aircraft_params: AircraftParameters,
                      hydraulic_spec: HydraulicSystemSpec) -> pd.DataFrame:
        """Run complete simulation for all locations"""
        
        results = []
        
        for loc_name, location in self.locations.items():
            # Calculate all analysis components
            stress_factors = self.calculate_stress_factors(location, env_conditions, aircraft_params)
            vibration_data = self.calculate_vibration_analysis(location, env_conditions, aircraft_params)
            failure_data = self.calculate_failure_probability(location, stress_factors, hydraulic_spec)
            safety_score = self.calculate_safety_score(location, stress_factors, vibration_data, failure_data)
            
            # Compile results
            result = {
                'location': location.name,
                'location_key': loc_name,
                'safety_score': safety_score,
                'total_stress': stress_factors['total_stress'],
                'vibration_amplitude': vibration_data['vibration_amplitude'],
                'failure_probability': failure_data['failure_probability'],
                'mtbf_hours': failure_data['mtbf_hours'],
                'accessibility_rating': location.accessibility_rating,
                'structural_integrity': location.structural_integrity,
                'resonance_risk': vibration_data['resonance_risk'],
                'natural_frequency': vibration_data['natural_frequency'],
                'wind_stress': stress_factors['wind_stress'],
                'turbulence_stress': stress_factors['turbulence_stress'],
                'gforce_stress': stress_factors['gforce_stress'],
                'temp_stress': stress_factors['temp_stress']
            }
            results.append(result)
        
        df = pd.DataFrame(results)
        df = df.sort_values('safety_score', ascending=False)
        
        self.simulation_results = {
            'dataframe': df,
            'conditions': env_conditions,
            'aircraft': aircraft_params,
            'hydraulic': hydraulic_spec
        }
        
        return df
    
    def monte_carlo_analysis(self, base_env: EnvironmentalConditions,
                           base_aircraft: AircraftParameters,
                           base_hydraulic: HydraulicSystemSpec,
                           n_simulations: int = 1000) -> pd.DataFrame:
        """Perform Monte Carlo analysis with varying conditions"""
        
        all_results = []
        
        for i in range(n_simulations):
            # Vary environmental conditions
            env = EnvironmentalConditions(
                wind_speed=np.random.normal(base_env.wind_speed, 20),
                turbulence_intensity=np.random.uniform(0, 10),
                g_force=np.random.normal(base_env.g_force, 0.5),
                temperature=np.random.normal(base_env.temperature, 10),
                altitude=np.random.normal(base_env.altitude, 5000)
            )
            
            # Vary aircraft parameters slightly
            aircraft = AircraftParameters(
                size_category=base_aircraft.size_category,
                wing_span=np.random.normal(base_aircraft.wing_span, 2),
                fuselage_length=np.random.normal(base_aircraft.fuselage_length, 3),
                max_weight=np.random.normal(base_aircraft.max_weight, 5000),
                cruise_speed=np.random.normal(base_aircraft.cruise_speed, 30)
            )
            
            # Run simulation
            df = self.run_simulation(env, aircraft, base_hydraulic)
            df['simulation_run'] = i
            all_results.append(df)
        
        return pd.concat(all_results, ignore_index=True)

def main():
    """Main execution function"""
    print("Aircraft Hydraulic System Safety Simulation")
    print("=" * 50)
    
    # Initialize simulator
    simulator = AircraftHydraulicSimulator()
    
    # Define baseline conditions
    env_conditions = EnvironmentalConditions(
        wind_speed=75.0,  # Moderate conditions
        turbulence_intensity=4.0,
        g_force=2.8,
        temperature=-45.0,
        altitude=37000.0
    )
    
    aircraft_params = AircraftParameters(
        size_category=3,  # Medium aircraft
        wing_span=36.0,
        fuselage_length=42.0,
        max_weight=75000.0,
        cruise_speed=460.0
    )
    
    hydraulic_spec = HydraulicSystemSpec(
        operating_pressure=3000.0,
        redundancy_level=2,
        flow_rate=28.0,
        system_criticality="primary"
    )
    
    # Run single simulation
    print("\nRunning baseline simulation...")
    results_df = simulator.run_simulation(env_conditions, aircraft_params, hydraulic_spec)
    
    print("\nSafety Rankings (Best to Worst):")
    print("-" * 40)
    for idx, row in results_df.iterrows():
        print(f"{row['location']:<20} Score: {row['safety_score']:.1f}")
    
    return simulator, results_df

if __name__ == "__main__":
    simulator, results = main()
