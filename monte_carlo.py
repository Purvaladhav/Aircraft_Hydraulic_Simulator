"""
Monte Carlo Analysis Module for Aircraft Hydraulic Systems
=========================================================

Performs robust statistical analysis using Monte Carlo methods to evaluate
hydraulic junction safety under varying operational conditions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

class MonteCarloAnalyzer:
    """Monte Carlo analysis for hydraulic system reliability"""
    
    def __init__(self, simulator):
        self.simulator = simulator
        self.mc_results = None
        self.sensitivity_results = None
    
    def run_monte_carlo_simulation(self, n_simulations=5000, 
                                  base_conditions=None, 
                                  variation_params=None):
        """
        Run comprehensive Monte Carlo simulation
        
        Args:
            n_simulations: Number of simulation runs
            base_conditions: Dictionary with base environmental conditions
            variation_params: Dictionary defining variation ranges for parameters
        """
        if base_conditions is None:
            base_conditions = {
                'wind_speed': 75.0,
                'turbulence_intensity': 4.0,
                'g_force': 2.5,
                'temperature': -40.0,
                'altitude': 35000.0,
                'aircraft_size': 3,
                'operating_pressure': 3000.0,
                'redundancy_level': 2
            }
        
        if variation_params is None:
            variation_params = {
                'wind_speed': {'type': 'normal', 'std': 25.0, 'min': 0, 'max': 200},
                'turbulence_intensity': {'type': 'uniform', 'min': 0, 'max': 10},
                'g_force': {'type': 'normal', 'std': 0.8, 'min': 1.0, 'max': 6.0},
                'temperature': {'type': 'normal', 'std': 15.0, 'min': -70, 'max': 50},
                'altitude': {'type': 'normal', 'std': 8000.0, 'min': 0, 'max': 45000},
                'operating_pressure': {'type': 'normal', 'std': 300.0, 'min': 1000, 'max': 5000}
            }
        
        print(f"Running Monte Carlo simulation with {n_simulations:,} iterations...")
        
        all_results = []
        
        for i in range(n_simulations):
            if i % 1000 == 0:
                print(f"  Progress: {i:,}/{n_simulations:,} ({100*i/n_simulations:.1f}%)")
            
            # Generate random parameters
            sim_params = self._generate_random_parameters(base_conditions, variation_params)
            
            # Import the classes
            from aircraft_hydraulic_simulator import (
                EnvironmentalConditions, 
                AircraftParameters, 
                HydraulicSystemSpec
            )
            
            # Create condition objects
            env_conditions = EnvironmentalConditions(
                wind_speed=sim_params['wind_speed'],
                turbulence_intensity=sim_params['turbulence_intensity'],
                g_force=sim_params['g_force'],
                temperature=sim_params['temperature'],
                altitude=sim_params['altitude']
            )
            
            aircraft_params = AircraftParameters(
                size_category=int(sim_params.get('aircraft_size', 3)),
                wing_span=35.0,
                fuselage_length=40.0,
                max_weight=70000.0,
                cruise_speed=450.0
            )
            
            hydraulic_spec = HydraulicSystemSpec(
                operating_pressure=sim_params['operating_pressure'],
                redundancy_level=int(sim_params.get('redundancy_level', 2)),
                flow_rate=25.0,
                system_criticality="primary"
            )
            
            # Run simulation
            try:
                df = self.simulator.run_simulation(env_conditions, aircraft_params, hydraulic_spec)
                df['simulation_id'] = i
                
                # Add parameter values to results
                for param, value in sim_params.items():
                    df[f'param_{param}'] = value
                
                all_results.append(df)
                
            except Exception as e:
                print(f"Warning: Simulation {i} failed: {e}")
                continue
        
        # Combine all results
        self.mc_results = pd.concat(all_results, ignore_index=True)
        print(f"Monte Carlo simulation completed. Total data points: {len(self.mc_results):,}")
        
        return self.mc_results
    
    def _generate_random_parameters(self, base_conditions, variation_params):
        """Generate random parameters based on specified distributions"""
        sim_params = base_conditions.copy()
        
        for param, config in variation_params.items():
            base_value = base_conditions[param]
            
            if config['type'] == 'normal':
                value = np.random.normal(base_value, config['std'])
            elif config['type'] == 'uniform':
                value = np.random.uniform(config['min'], config['max'])
            elif config['type'] == 'lognormal':
                # For parameters that can't be negative
                sigma = config.get('sigma', 0.3)
                value = np.random.lognormal(np.log(base_value), sigma)
            else:
                value = base_value
            
            # Apply bounds if specified
            if 'min' in config:
                value = max(value, config['min'])
            if 'max' in config:
                value = min(value, config['max'])
            
            sim_params[param] = value
        
        return sim_params
    
    def analyze_statistical_distributions(self):
        """Analyze statistical distributions of safety metrics"""
        if self.mc_results is None:
            raise ValueError("Run Monte Carlo simulation first")
        
        analysis = {}
        locations = self.mc_results['location_key'].unique()
        metrics = ['safety_score', 'total_stress', 'vibration_amplitude', 'failure_probability']
        
        for location in locations:
            location_data = self.mc_results[self.mc_results['location_key'] == location]
            analysis[location] = {}
            
            for metric in metrics:
                data = location_data[metric].dropna()
                
                analysis[location][metric] = {
                    'mean': data.mean(),
                    'std': data.std(),
                    'min': data.min(),
                    'max': data.max(),
                    'p5': data.quantile(0.05),
                    'p25': data.quantile(0.25),
                    'p50': data.quantile(0.50),
                    'p75': data.quantile(0.75),
                    'p95': data.quantile(0.95),
                    'skewness': stats.skew(data),
                    'kurtosis': stats.kurtosis(data)
                }
        
        return analysis
    
    def perform_sensitivity_analysis(self):
        """Perform sensitivity analysis to identify key parameters"""
        if self.mc_results is None:
            raise ValueError("Run Monte Carlo simulation first")
        
        param_columns = [col for col in self.mc_results.columns if col.startswith('param_')]
        locations = self.mc_results['location_key'].unique()
        
        sensitivity_results = {}
        
        for location in locations:
            location_data = self.mc_results[self.mc_results['location_key'] == location]
            sensitivity_results[location] = {}
            
            # Calculate correlation coefficients
            correlations = {}
            for param_col in param_columns:
                param_name = param_col.replace('param_', '')
                corr_safety = location_data[param_col].corr(location_data['safety_score'])
                corr_stress = location_data[param_col].corr(location_data['total_stress'])
                corr_vibration = location_data[param_col].corr(location_data['vibration_amplitude'])
                corr_failure = location_data[param_col].corr(location_data['failure_probability'])
                
                correlations[param_name] = {
                    'safety_score': corr_safety,
                    'total_stress': corr_stress,
                    'vibration_amplitude': corr_vibration,
                    'failure_probability': corr_failure
                }
            
            sensitivity_results[location]['correlations'] = correlations
            
            # Perform partial rank correlation (Spearman)
            spearman_results = {}
            for param_col in param_columns:
                param_name = param_col.replace('param_', '')
                spearman_safety, p_val = stats.spearmanr(
                    location_data[param_col], location_data['safety_score']
                )
                spearman_results[param_name] = {
                    'coefficient': spearman_safety,
                    'p_value': p_val,
                    'significant': p_val < 0.05
                }
            
            sensitivity_results[location]['spearman'] = spearman_results
        
        self.sensitivity_results = sensitivity_results
        return sensitivity_results
    
    def calculate_risk_metrics(self):
        """Calculate advanced risk metrics"""
        if self.mc_results is None:
            raise ValueError("Run Monte Carlo simulation first")
        
        risk_metrics = {}
        locations = self.mc_results['location_key'].unique()
        
        for location in locations:
            location_data = self.mc_results[self.mc_results['location_key'] == location]
            
            # Value at Risk (VaR) - 5% worst case for safety score
            safety_var_5 = location_data['safety_score'].quantile(0.05)
            safety_var_1 = location_data['safety_score'].quantile(0.01)
            
            # Expected Shortfall (Conditional VaR)
            safety_cvar_5 = location_data[
                location_data['safety_score'] <= safety_var_5
            ]['safety_score'].mean()
            
            # Probability of critical failure (safety score < 40)
            prob_critical = (location_data['safety_score'] < 40).mean()
            
            # Stress exceedance probability
            prob_high_stress = (location_data['total_stress'] > 0.6).mean()
            
            # Expected failure rate
            expected_failure_rate = location_data['failure_probability'].mean()
            
            # Reliability index (simplified)
            reliability_index = (location_data['safety_score'].mean() - 40) / location_data['safety_score'].std()
            
            risk_metrics[location] = {
                'safety_var_5': safety_var_5,
                'safety_var_1': safety_var_1,
                'safety_cvar_5': safety_cvar_5,
                'prob_critical': prob_critical,
                'prob_high_stress': prob_high_stress,
                'expected_failure_rate': expected_failure_rate,
                'reliability_index': reliability_index
            }
        
        return risk_metrics
    
    def plot_monte_carlo_results(self, figsize=(20, 15)):
        """Create comprehensive Monte Carlo results visualization"""
        if self.mc_results is None:
            raise ValueError("Run Monte Carlo simulation first")
        
        fig, axes = plt.subplots(4, 3, figsize=figsize)
        fig.suptitle('Monte Carlo Analysis Results', fontsize=16, fontweight='bold')
        
        locations = self.mc_results['location_key'].unique()
        
        # 1. Safety Score Distributions
        ax = axes[0, 0]
        for location in locations:
            data = self.mc_results[self.mc_results['location_key'] == location]['safety_score']
            ax.hist(data, alpha=0.6, bins=50, label=location, density=True)
        ax.set_xlabel('Safety Score')
        ax.set_ylabel('Density')
        ax.set_title('Safety Score Distributions')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Box plots of safety scores
        ax = axes[0, 1]
        safety_data = []
        labels = []
        for location in locations:
            data = self.mc_results[self.mc_results['location_key'] == location]['safety_score']
            safety_data.append(data)
            labels.append(location[:8])
        
        ax.boxplot(safety_data, labels=labels)
        ax.set_ylabel('Safety Score')
        ax.set_title('Safety Score Box Plots')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        # 3. Failure Probability Distributions
        ax = axes[0, 2]
        for location in locations:
            data = self.mc_results[self.mc_results['location_key'] == location]['failure_probability'] * 1000
            ax.hist(data, alpha=0.6, bins=50, label=location, density=True)
        ax.set_xlabel('Failure Probability (‰)')
        ax.set_ylabel('Density')
        ax.set_title('Failure Probability Distributions')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Stress vs Safety Scatter (sample)
        ax = axes[1, 0]
        sample_data = self.mc_results.sample(min(5000, len(self.mc_results)))
        for location in locations:
            loc_data = sample_data[sample_data['location_key'] == location]
            ax.scatter(loc_data['total_stress'], loc_data['safety_score'], 
                      alpha=0.5, s=10, label=location)
        ax.set_xlabel('Total Stress')
        ax.set_ylabel('Safety Score')
        ax.set_title('Stress vs Safety (Sample)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 5. Parameter Sensitivity (Wind Speed)
        ax = axes[1, 1]
        sample_data = self.mc_results.sample(min(3000, len(self.mc_results)))
        for location in locations:
            loc_data = sample_data[sample_data['location_key'] == location]
            ax.scatter(loc_data['param_wind_speed'], loc_data['safety_score'], 
                      alpha=0.5, s=10, label=location)
        ax.set_xlabel('Wind Speed (kt)')
        ax.set_ylabel('Safety Score')
        ax.set_title('Wind Speed Sensitivity')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 6. Vibration Analysis
        ax = axes[1, 2]
        for location in locations:
            data = self.mc_results[self.mc_results['location_key'] == location]['vibration_amplitude']
            ax.hist(data, alpha=0.6, bins=50, label=location, density=True)
        ax.set_xlabel('Vibration Amplitude')
        ax.set_ylabel('Density')
        ax.set_title('Vibration Distributions')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 7. Risk Heatmap
        ax = axes[2, 0]
        risk_data = []
        risk_labels = []
        
        for location in locations:
            loc_data = self.mc_results[self.mc_results['location_key'] == location]
            prob_critical = (loc_data['safety_score'] < 50).mean()
            prob_high_stress = (loc_data['total_stress'] > 0.5).mean()
            prob_high_vibration = (loc_data['vibration_amplitude'] > 0.5).mean()
            
            risk_data.append([prob_critical, prob_high_stress, prob_high_vibration])
            risk_labels.append(location[:8])
        
        im = ax.imshow(risk_data, cmap='Reds', aspect='auto')
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['Critical Safety', 'High Stress', 'High Vibration'])
        ax.set_yticks(range(len(risk_labels)))
        ax.set_yticklabels(risk_labels)
        ax.set_title('Risk Probability Heatmap')
        plt.colorbar(im, ax=ax)
        
        # 8. Cumulative Distribution Functions
        ax = axes[2, 1]
        for location in locations:
            data = self.mc_results[self.mc_results['location_key'] == location]['safety_score']
            sorted_data = np.sort(data)
            p = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
            ax.plot(sorted_data, p, label=location, linewidth=2)
        ax.set_xlabel('Safety Score')
        ax.set_ylabel('Cumulative Probability')
        ax.set_title('Safety Score CDFs')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 9. Parameter Correlation Matrix (for one location)
        ax = axes[2, 2]
        reference_location = locations[0]  # Use first location as reference
        ref_data = self.mc_results[self.mc_results['location_key'] == reference_location]
        
        param_cols = ['param_wind_speed', 'param_turbulence_intensity', 
                     'param_g_force', 'param_operating_pressure']
        metric_cols = ['safety_score', 'total_stress', 'vibration_amplitude']
        
        if all(col in ref_data.columns for col in param_cols + metric_cols):
            corr_data = ref_data[param_cols + metric_cols].corr()
            im = ax.imshow(corr_data, cmap='RdBu_r', vmin=-1, vmax=1)
            ax.set_xticks(range(len(corr_data.columns)))
            ax.set_yticks(range(len(corr_data.columns)))
            ax.set_xticklabels([col.replace('param_', '') for col in corr_data.columns], rotation=45)
            ax.set_yticklabels([col.replace('param_', '') for col in corr_data.columns])
            ax.set_title(f'Correlation Matrix ({reference_location})')
            plt.colorbar(im, ax=ax)
            
            # Add correlation values
            for i in range(len(corr_data.columns)):
                for j in range(len(corr_data.columns)):
                    text = ax.text(j, i, f'{corr_data.iloc[i, j]:.2f}',
                                 ha="center", va="center", color="black", fontsize=8)
        
        # 10. Safety margin analysis
        ax = axes[3, 0]
        for location in locations:
            loc_data = self.mc_results[self.mc_results['location_key'] == location]
            safety_margin = 100 - loc_data['safety_score']  # Higher margin = worse safety
            ax.hist(safety_margin, alpha=0.6, bins=30, label=location, density=True)
        ax.set_xlabel('Safety Margin (100 - Safety Score)')
        ax.set_ylabel('Density')
        ax.set_title('Safety Margin Distributions')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 11. Extreme value analysis
        ax = axes[3, 1]
        percentiles = [1, 5, 10, 90, 95, 99]
        
        for location in locations:
            loc_data = self.mc_results[self.mc_results['location_key'] == location]
            perc_values = [loc_data['safety_score'].quantile(p/100) for p in percentiles]
            ax.plot(percentiles, perc_values, 'o-', label=location, linewidth=2, markersize=6)
        
        ax.set_xlabel('Percentile')
        ax.set_ylabel('Safety Score')
        ax.set_title('Extreme Value Analysis')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 12. Reliability comparison
        ax = axes[3, 2]
        reliability_data = []
        for location in locations:
            loc_data = self.mc_results[self.mc_results['location_key'] == location]
            # Calculate probability of safety score > various thresholds
            thresholds = [60, 70, 80, 90]
            probs = [(loc_data['safety_score'] > thresh).mean() for thresh in thresholds]
            reliability_data.append(probs)
        
        x_pos = np.arange(len(locations))
        width = 0.2
        
        for i, threshold in enumerate(thresholds):
            values = [reliability_data[j][i] for j in range(len(locations))]
            ax.bar(x_pos + i * width, values, width, label=f'Score > {threshold}', alpha=0.8)
        
        ax.set_xlabel('Location')
        ax.set_ylabel('Probability')
        ax.set_title('Reliability Thresholds')
        ax.set_xticks(x_pos + width * 1.5)
        ax.set_xticklabels([loc[:8] for loc in locations], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def generate_monte_carlo_report(self):
        """Generate comprehensive Monte Carlo analysis report"""
        if self.mc_results is None:
            raise ValueError("Run Monte Carlo simulation first")
        
        # Calculate statistics
        stats_analysis = self.analyze_statistical_distributions()
        risk_metrics = self.calculate_risk_metrics()
        
        report = []
        report.append("MONTE CARLO ANALYSIS REPORT")
        report.append("=" * 50)
        report.append(f"Total simulations: {self.mc_results['simulation_id'].nunique():,}")
        report.append(f"Data points analyzed: {len(self.mc_results):,}")
        report.append("")
        
        # Statistical Summary
        report.append("STATISTICAL SUMMARY")
        report.append("-" * 25)
        
        locations = self.mc_results['location_key'].unique()
        
        for location in locations:
            location_name = self.mc_results[self.mc_results['location_key'] == location]['location'].iloc[0]
            stats = stats_analysis[location]['safety_score']
            risk = risk_metrics[location]
            
            report.append(f"\n{location_name.upper()}")
            report.append(f"  Safety Score Statistics:")
            report.append(f"    Mean: {stats['mean']:.1f}")
            report.append(f"    Std Dev: {stats['std']:.1f}")
            report.append(f"    5th Percentile: {stats['p5']:.1f}")
            report.append(f"    95th Percentile: {stats['p95']:.1f}")
            report.append(f"  Risk Metrics:")
            report.append(f"    VaR (5%): {risk['safety_var_5']:.1f}")
            report.append(f"    Prob. Critical Failure: {risk['prob_critical']:.1%}")
            report.append(f"    Expected Failure Rate: {risk['expected_failure_rate']*1000:.2f}‰")
            report.append(f"    Reliability Index: {risk['reliability_index']:.2f}")
        
        # Ranking by robustness
        report.append("\nROBUSTNESS RANKING")
        report.append("-" * 22)
        
        # Calculate robustness score (combination of mean safety and low variance)
        robustness_scores = {}
        for location in locations:
            stats = stats_analysis[location]['safety_score']
            # Robustness = high mean safety + low variance + low VaR
            robustness = stats['mean'] - 0.5 * stats['std'] + 0.3 * stats['p5']
            robustness_scores[location] = robustness
        
        # Sort by robustness
        sorted_locations = sorted(robustness_scores.items(), 
                                key=lambda x: x[1], reverse=True)
        
        for i, (location, score) in enumerate(sorted_locations, 1):
            location_name = self.mc_results[self.mc_results['location_key'] == location]['location'].iloc[0]
            report.append(f"{i}. {location_name} (Robustness Score: {score:.1f})")
        
        # Key Findings
        report.append("\nKEY FINDINGS")
        report.append("-" * 15)
        
        # Most reliable location
        best_location = sorted_locations[0][0]
        best_name = self.mc_results[self.mc_results['location_key'] == best_location]['location'].iloc[0]
        report.append(f"• Most reliable location: {best_name}")
        
        # Highest risk location
        worst_location = sorted_locations[-1][0]
        worst_name = self.mc_results[self.mc_results['location_key'] == worst_location]['location'].iloc[0]
        report.append(f"• Highest risk location: {worst_name}")
        
        # Identify locations with high variability
        high_var_locations = []
        for location in locations:
            cv = stats_analysis[location]['safety_score']['std'] / stats_analysis[location]['safety_score']['mean']
            if cv > 0.15:  # Coefficient of variation > 15%
                location_name = self.mc_results[self.mc_results['location_key'] == location]['location'].iloc[0]
                high_var_locations.append(location_name)
        
        if high_var_locations:
            report.append(f"• High variability locations: {', '.join(high_var_locations)}")
        
        return "\n".join(report)

def main():
    """Main function for testing Monte Carlo analysis"""
    print("Monte Carlo Analysis Module for Aircraft Hydraulic Systems")
    print("Import this module and use with the main simulator")
    print("Example usage:")
    print("  from monte_carlo import MonteCarloAnalyzer")
    print("  analyzer = MonteCarloAnalyzer(simulator)")
    print("  mc_results = analyzer.run_monte_carlo_simulation(n_simulations=1000)")

if __name__ == "__main__":
    main()
