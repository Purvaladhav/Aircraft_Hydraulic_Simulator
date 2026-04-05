"""
Visualization Module for Aircraft Hydraulic System Analysis
==========================================================

Advanced plotting and analysis tools for hydraulic system safety simulation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class HydraulicAnalysisVisualizer:
    """Advanced visualization tools for hydraulic system analysis"""
    
    def __init__(self, simulator, results_df):
        self.simulator = simulator
        self.results_df = results_df
        self.setup_plotting_style()
    
    def setup_plotting_style(self):
        """Set up consistent plotting style"""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # Custom color scheme
        self.colors = {
            'safe': '#2E8B57',      # Sea green
            'moderate': '#FFD700',   # Gold
            'risky': '#DC143C',     # Crimson
            'critical': '#8B0000'   # Dark red
        }
        
        self.safety_thresholds = {
            'excellent': 85,
            'good': 70,
            'fair': 55,
            'poor': 40
        }
    
    def plot_aircraft_schematic_with_results(self, figsize=(16, 10)):
        """Create aircraft schematic with safety analysis overlay"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Aircraft schematic (top view)
        ax1.set_xlim(0, 10)
        ax1.set_ylim(0, 8)
        ax1.set_aspect('equal')
        
        # Draw aircraft outline (top view)
        # Fuselage
        fuselage = Rectangle((1, 3.5), 8, 1, facecolor='lightgray', 
                           edgecolor='black', linewidth=2, alpha=0.7)
        ax1.add_patch(fuselage)
        
        # Wings
        left_wing = Rectangle((3, 1.5), 4, 2, facecolor='lightblue', 
                            edgecolor='black', linewidth=1.5, alpha=0.7)
        right_wing = Rectangle((3, 4.5), 4, 2, facecolor='lightblue', 
                             edgecolor='black', linewidth=1.5, alpha=0.7)
        ax1.add_patch(left_wing)
        ax1.add_patch(right_wing)
        
        # Vertical stabilizer
        vstab = Rectangle((8, 3.7), 1, 0.6, facecolor='lightcoral', 
                         edgecolor='black', linewidth=1.5, alpha=0.7)
        ax1.add_patch(vstab)
        
        # Plot junction locations with safety color coding
        locations_plot = {
            'center_fuselage': (5, 4),
            'wing_root': (3.5, 4),
            'wing_mid_span': (4, 2.5),
            'wing_tip': (6.5, 1.8),
            'vertical_fin_tip': (8.5, 4),
            'tail_section': (8, 4),
            'nose_section': (1.5, 4)
        }
        
        for loc_key, (x, y) in locations_plot.items():
            if loc_key in self.results_df['location_key'].values:
                safety_score = self.results_df[
                    self.results_df['location_key'] == loc_key
                ]['safety_score'].iloc[0]
                
                # Color based on safety score
                if safety_score >= self.safety_thresholds['excellent']:
                    color = self.colors['safe']
                elif safety_score >= self.safety_thresholds['good']:
                    color = self.colors['moderate']
                elif safety_score >= self.safety_thresholds['fair']:
                    color = self.colors['risky']
                else:
                    color = self.colors['critical']
                
                # Plot junction point
                circle = Circle((x, y), 0.2, facecolor=color, edgecolor='black', 
                              linewidth=2, alpha=0.8)
                ax1.add_patch(circle)
                
                # Add safety score label
                ax1.text(x, y-0.5, f'{safety_score:.0f}', ha='center', va='top', 
                        fontsize=9, fontweight='bold')
        
        ax1.set_title('Aircraft Hydraulic Junction Locations\n(Safety Scores)', 
                     fontsize=14, fontweight='bold')
        ax1.set_xlabel('Aircraft Length (normalized)')
        ax1.set_ylabel('Aircraft Width (normalized)')
        ax1.grid(True, alpha=0.3)
        
        # Add legend
        legend_elements = [
            plt.Circle((0, 0), 0.1, facecolor=self.colors['safe'], 
                      label=f'Excellent (≥{self.safety_thresholds["excellent"]})'),
            plt.Circle((0, 0), 0.1, facecolor=self.colors['moderate'], 
                      label=f'Good (≥{self.safety_thresholds["good"]})'),
            plt.Circle((0, 0), 0.1, facecolor=self.colors['risky'], 
                      label=f'Fair (≥{self.safety_thresholds["fair"]})'),
            plt.Circle((0, 0), 0.1, facecolor=self.colors['critical'], 
                      label='Poor (<40)')
        ]
        ax1.legend(handles=legend_elements, loc='upper left', fontsize=10)
        
        # Safety score ranking (bar chart)
        sorted_df = self.results_df.sort_values('safety_score', ascending=True)
        bars = ax2.barh(range(len(sorted_df)), sorted_df['safety_score'])
        
        # Color bars based on safety score
        for i, (bar, score) in enumerate(zip(bars, sorted_df['safety_score'])):
            if score >= self.safety_thresholds['excellent']:
                bar.set_color(self.colors['safe'])
            elif score >= self.safety_thresholds['good']:
                bar.set_color(self.colors['moderate'])
            elif score >= self.safety_thresholds['fair']:
                bar.set_color(self.colors['risky'])
            else:
                bar.set_color(self.colors['critical'])
        
        ax2.set_yticks(range(len(sorted_df)))
        ax2.set_yticklabels(sorted_df['location'], fontsize=10)
        ax2.set_xlabel('Safety Score', fontsize=12)
        ax2.set_title('Safety Score Rankings', fontsize=14, fontweight='bold')
        ax2.grid(True, axis='x', alpha=0.3)
        
        # Add score values on bars
        for i, (score, stress) in enumerate(zip(sorted_df['safety_score'], 
                                              sorted_df['total_stress'])):
            ax2.text(score + 1, i, f'{score:.1f}', va='center', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_comprehensive_analysis_dashboard(self, figsize=(20, 12)):
        """Create comprehensive analysis dashboard"""
        fig = plt.figure(figsize=figsize)
        
        # Create grid layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # 1. Safety Score vs Stress Level
        ax1 = fig.add_subplot(gs[0, 0])
        scatter = ax1.scatter(self.results_df['total_stress'], 
                            self.results_df['safety_score'],
                            c=self.results_df['failure_probability'], 
                            s=100, alpha=0.7, cmap='RdYlGn_r')
        ax1.set_xlabel('Total Stress Factor')
        ax1.set_ylabel('Safety Score')
        ax1.set_title('Safety vs Stress Analysis')
        ax1.grid(True, alpha=0.3)
        
        # Add location labels
        for idx, row in self.results_df.iterrows():
            ax1.annotate(row['location'][:8], 
                        (row['total_stress'], row['safety_score']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, alpha=0.8)
        
        plt.colorbar(scatter, ax=ax1, label='Failure Probability')
        
        # 2. Vibration Analysis
        ax2 = fig.add_subplot(gs[0, 1])
        bars = ax2.bar(range(len(self.results_df)), 
                      self.results_df['vibration_amplitude'])
        ax2.set_xlabel('Location')
        ax2.set_ylabel('Vibration Amplitude')
        ax2.set_title('Vibration Analysis')
        ax2.set_xticks(range(len(self.results_df)))
        ax2.set_xticklabels([loc[:8] for loc in self.results_df['location']], 
                           rotation=45, ha='right')
        ax2.grid(True, alpha=0.3)
        
        # Color bars by vibration level
        for bar, vib in zip(bars, self.results_df['vibration_amplitude']):
            if vib < 0.3:
                bar.set_color(self.colors['safe'])
            elif vib < 0.6:
                bar.set_color(self.colors['moderate'])
            else:
                bar.set_color(self.colors['risky'])
        
        # 3. Accessibility vs Structural Integrity
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.scatter(self.results_df['accessibility_rating'], 
                   self.results_df['structural_integrity'],
                   s=100, alpha=0.7, c='skyblue', edgecolors='black')
        ax3.set_xlabel('Accessibility Rating')
        ax3.set_ylabel('Structural Integrity')
        ax3.set_title('Accessibility vs Integrity')
        ax3.grid(True, alpha=0.3)
        
        for idx, row in self.results_df.iterrows():
            ax3.annotate(row['location'][:8], 
                        (row['accessibility_rating'], row['structural_integrity']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8)
        
        # 4. Failure Probability Analysis
        ax4 = fig.add_subplot(gs[0, 3])
        sorted_failure = self.results_df.sort_values('failure_probability')
        bars = ax4.bar(range(len(sorted_failure)), 
                      sorted_failure['failure_probability'] * 1000)  # Convert to per 1000
        ax4.set_xlabel('Location')
        ax4.set_ylabel('Failure Probability (per 1000 operations)')
        ax4.set_title('Failure Probability Comparison')
        ax4.set_xticks(range(len(sorted_failure)))
        ax4.set_xticklabels([loc[:8] for loc in sorted_failure['location']], 
                           rotation=45, ha='right')
        ax4.grid(True, alpha=0.3)
        
        # 5. Stress Components Breakdown
        ax5 = fig.add_subplot(gs[1, :2])
        stress_components = ['wind_stress', 'turbulence_stress', 'gforce_stress', 'temp_stress']
        stress_data = self.results_df[stress_components].values
        
        bottom = np.zeros(len(self.results_df))
        colors_stress = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        for i, (component, color) in enumerate(zip(stress_components, colors_stress)):
            ax5.bar(range(len(self.results_df)), stress_data[:, i], 
                   bottom=bottom, label=component.replace('_', ' ').title(), 
                   color=color, alpha=0.8)
            bottom += stress_data[:, i]
        
        ax5.set_xlabel('Location')
        ax5.set_ylabel('Stress Contribution')
        ax5.set_title('Stress Components Breakdown')
        ax5.set_xticks(range(len(self.results_df)))
        ax5.set_xticklabels([loc[:8] for loc in self.results_df['location']], 
                           rotation=45, ha='right')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. MTBF Analysis
        ax6 = fig.add_subplot(gs[1, 2:])
        mtbf_hours = self.results_df['mtbf_hours'].replace([np.inf], 1e6)  # Cap infinite values
        bars = ax6.bar(range(len(self.results_df)), mtbf_hours / 1000)  # Convert to thousands
        ax6.set_xlabel('Location')
        ax6.set_ylabel('MTBF (Thousands of Hours)')
        ax6.set_title('Mean Time Between Failures')
        ax6.set_xticks(range(len(self.results_df)))
        ax6.set_xticklabels([loc[:8] for loc in self.results_df['location']], 
                           rotation=45, ha='right')
        ax6.grid(True, alpha=0.3)
        
        # Color bars by MTBF level
        for bar, mtbf in zip(bars, mtbf_hours):
            if mtbf > 500000:
                bar.set_color(self.colors['safe'])
            elif mtbf > 200000:
                bar.set_color(self.colors['moderate'])
            elif mtbf > 100000:
                bar.set_color(self.colors['risky'])
            else:
                bar.set_color(self.colors['critical'])
        
        # 7. Overall Ranking Table
        ax7 = fig.add_subplot(gs[2, :])
        ax7.axis('tight')
        ax7.axis('off')
        
        # Create ranking table
        ranking_data = self.results_df[['location', 'safety_score', 'total_stress', 
                                       'vibration_amplitude', 'failure_probability',
                                       'accessibility_rating']].copy()
        ranking_data['failure_probability'] = ranking_data['failure_probability'] * 1000
        ranking_data = ranking_data.round(3)
        
        table = ax7.table(cellText=ranking_data.values,
                         colLabels=['Location', 'Safety Score', 'Total Stress', 
                                   'Vibration', 'Failure Prob (‰)', 'Accessibility'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Color code table rows by safety score
        for i, score in enumerate(ranking_data['safety_score']):
            if score >= self.safety_thresholds['excellent']:
                color = '#E8F5E8'
            elif score >= self.safety_thresholds['good']:
                color = '#FFF8DC'
            elif score >= self.safety_thresholds['fair']:
                color = '#FFE4E1'
            else:
                color = '#FFCCCB'
            
            for j in range(len(ranking_data.columns)):
                table[(i+1, j)].set_facecolor(color)
        
        plt.suptitle('Aircraft Hydraulic System Safety Analysis Dashboard', 
                     fontsize=16, fontweight='bold', y=0.98)
        
        return fig
    
    def create_interactive_plotly_dashboard(self):
        """Create interactive Plotly dashboard"""
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=('Safety Scores', 'Stress vs Safety', 'Vibration Analysis',
                           'Failure Probability', 'MTBF Analysis', 'Component Breakdown'),
            specs=[[{"type": "bar"}, {"type": "scatter"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}, {"type": "bar"}]]
        )
        
        # 1. Safety Scores Bar Chart
        fig.add_trace(
            go.Bar(x=self.results_df['location'], 
                  y=self.results_df['safety_score'],
                  name='Safety Score',
                  marker_color=self.results_df['safety_score'],
                  marker_colorscale='RdYlGn',
                  text=self.results_df['safety_score'].round(1),
                  textposition='auto'),
            row=1, col=1
        )
        
        # 2. Safety vs Stress Scatter
        fig.add_trace(
            go.Scatter(x=self.results_df['total_stress'],
                      y=self.results_df['safety_score'],
                      mode='markers+text',
                      text=self.results_df['location'],
                      textposition='top center',
                      marker=dict(size=10, 
                                color=self.results_df['failure_probability'],
                                colorscale='RdYlGn_r',
                                showscale=True),
                      name='Safety vs Stress'),
            row=1, col=2
        )
        
        # 3. Vibration Analysis
        fig.add_trace(
            go.Bar(x=self.results_df['location'],
                  y=self.results_df['vibration_amplitude'],
                  name='Vibration Amplitude',
                  marker_color='orange'),
            row=1, col=3
        )
        
        # 4. Failure Probability
        fig.add_trace(
            go.Bar(x=self.results_df['location'],
                  y=self.results_df['failure_probability'] * 1000,
                  name='Failure Prob (‰)',
                  marker_color='red'),
            row=2, col=1
        )
        
        # 5. MTBF Analysis
        mtbf_capped = self.results_df['mtbf_hours'].replace([np.inf], 1e6) / 1000
        fig.add_trace(
            go.Bar(x=self.results_df['location'],
                  y=mtbf_capped,
                  name='MTBF (k hours)',
                  marker_color='green'),
            row=2, col=2
        )
        
        # 6. Component Breakdown - Stacked Bar
        stress_components = ['wind_stress', 'turbulence_stress', 'gforce_stress', 'temp_stress']
        for component in stress_components:
            fig.add_trace(
                go.Bar(x=self.results_df['location'],
                      y=self.results_df[component],
                      name=component.replace('_', ' ').title()),
                row=2, col=3
            )
        
        fig.update_layout(
            title_text="Interactive Aircraft Hydraulic Safety Analysis",
            title_x=0.5,
            height=800,
            showlegend=True
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Location", row=1, col=1)
        fig.update_yaxes(title_text="Safety Score", row=1, col=1)
        
        fig.update_xaxes(title_text="Total Stress", row=1, col=2)
        fig.update_yaxes(title_text="Safety Score", row=1, col=2)
        
        return fig
    
    def generate_engineering_report(self):
        """Generate a comprehensive engineering analysis report"""
        report = []
        report.append("AIRCRAFT HYDRAULIC SYSTEM SAFETY ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Executive Summary
        report.append("EXECUTIVE SUMMARY")
        report.append("-" * 20)
        best_location = self.results_df.iloc[0]
        worst_location = self.results_df.iloc[-1]
        
        report.append(f"Safest Location: {best_location['location']} (Score: {best_location['safety_score']:.1f})")
        report.append(f"Riskiest Location: {worst_location['location']} (Score: {worst_location['safety_score']:.1f})")
        report.append("")
        
        # Detailed Analysis
        report.append("DETAILED LOCATION ANALYSIS")
        report.append("-" * 30)
        
        for _, row in self.results_df.iterrows():
            report.append(f"\n{row['location'].upper()}")
            report.append(f"  Safety Score: {row['safety_score']:.1f}/100")
            report.append(f"  Total Stress Factor: {row['total_stress']:.3f}")
            report.append(f"  Vibration Amplitude: {row['vibration_amplitude']:.3f}")
            report.append(f"  Failure Probability: {row['failure_probability']*1000:.3f}‰")
            report.append(f"  MTBF: {row['mtbf_hours']:.0f} hours")
            report.append(f"  Accessibility: {row['accessibility_rating']:.2f}")
            report.append(f"  Structural Integrity: {row['structural_integrity']:.2f}")
            
            # Risk Assessment
            if row['safety_score'] >= 85:
                risk_level = "LOW RISK - Recommended for primary systems"
            elif row['safety_score'] >= 70:
                risk_level = "MODERATE RISK - Acceptable for secondary systems"
            elif row['safety_score'] >= 55:
                risk_level = "HIGH RISK - Requires additional safety measures"
            else:
                risk_level = "CRITICAL RISK - Not recommended"
            
            report.append(f"  Risk Assessment: {risk_level}")
        
        # Recommendations
        report.append("\nENGINEERING RECOMMENDATIONS")
        report.append("-" * 35)
        
        # Primary system recommendations
        primary_candidates = self.results_df[self.results_df['safety_score'] >= 80]
        if len(primary_candidates) > 0:
            report.append("PRIMARY HYDRAULIC SYSTEMS:")
            for _, row in primary_candidates.iterrows():
                report.append(f"  • {row['location']} - Excellent safety characteristics")
        
        # Secondary system recommendations
        secondary_candidates = self.results_df[
            (self.results_df['safety_score'] >= 65) & 
            (self.results_df['safety_score'] < 80)
        ]
        if len(secondary_candidates) > 0:
            report.append("\nSECONDARY HYDRAULIC SYSTEMS:")
            for _, row in secondary_candidates.iterrows():
                report.append(f"  • {row['location']} - Acceptable with monitoring")
        
        # Locations to avoid
        avoid_candidates = self.results_df[self.results_df['safety_score'] < 55]
        if len(avoid_candidates) > 0:
            report.append("\nLOCATIONS TO AVOID:")
            for _, row in avoid_candidates.iterrows():
                report.append(f"  • {row['location']} - High risk, not suitable")
        
        # Critical findings
        report.append("\nCRITICAL FINDINGS")
        report.append("-" * 20)
        
        if 'vertical_fin_tip' in self.results_df['location_key'].values:
            fin_tip_data = self.results_df[
                self.results_df['location_key'] == 'vertical_fin_tip'
            ].iloc[0]
            report.append(f"• Vertical fin tip shows extreme risk (Score: {fin_tip_data['safety_score']:.1f})")
            report.append("  - Highest stress concentration")
            report.append("  - Maximum vibration exposure")
            report.append("  - Poor accessibility for maintenance")
            report.append("  - Structural warping under load")
        
        if 'wing_tip' in self.results_df['location_key'].values:
            wing_tip_data = self.results_df[
                self.results_df['location_key'] == 'wing_tip'
            ].iloc[0]
            report.append(f"• Wing tip location high risk (Score: {wing_tip_data['safety_score']:.1f})")
            report.append("  - Flutter and oscillation effects")
            report.append("  - Temperature extremes")
            report.append("  - Difficult maintenance access")
        
        return "\n".join(report)

def main():
    """Main visualization function"""
    # This would typically import the simulator results
    print("Hydraulic Analysis Visualizer")
    print("Import this module with your simulator results to create visualizations")
    print("Example usage:")
    print("  from visualization import HydraulicAnalysisVisualizer")
    print("  viz = HydraulicAnalysisVisualizer(simulator, results_df)")
    print("  viz.plot_aircraft_schematic_with_results()")

if __name__ == "__main__":
    main()
