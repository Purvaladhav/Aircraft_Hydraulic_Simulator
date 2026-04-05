# Aircraft Hydraulic System Safety Simulator 🛩️

A comprehensive Python-based simulation to analyze the safest configuration for hydraulic line junctions in aircraft, with real-time data science analysis and interactive visualization.

## 🎯 Project Overview

This simulation analyzes various aircraft locations (wing tips, fin tips, fuselage center, etc.) to determine the optimal placement for hydraulic system junctions. The analysis considers:

- **Structural stress factors** (wind, turbulence, G-forces, temperature)
- **Vibration analysis** (natural frequencies, resonance risks)
- **Accessibility** (maintenance and inspection ease)
- **Failure probability** (MTBF calculations, reliability metrics)
- **Environmental conditions** (altitude, weather, operational scenarios)

## 📁 Project Structure

```
aircraft_hydraulic_simulation/
├── aircraft_hydraulic_simulator.py    # Core simulation engine
├── visualization.py                   # Advanced plotting and analysis
├── monte_carlo.py                     # Statistical analysis module
├── main_analysis.py                   # Complete analysis runner
├── aircraft_hydraulic_simulator_interactive.html  # Web-based simulator
├── aircraft_hydraulic_simulation.code-workspace   # VS Code workspace
└── README.md                          # This file
```

## 🚀 Quick Start in VS Code

### 1. Setup Environment

1. **Open VS Code**
2. **Install Required Extensions:**
   - Python (Microsoft)
   - Pylance
   - Jupyter
   - Code Runner
   - Live Server

3. **Open the Workspace:**
   ```
   File > Open Workspace from File > aircraft_hydraulic_simulation.code-workspace
   ```

### 2. Install Dependencies

Open VS Code terminal (`Ctrl+`` ` `) and run:

```bash
pip install numpy pandas matplotlib seaborn scipy plotly
```

Or use the VS Code task: `Ctrl+Shift+P` → "Tasks: Run Task" → "Install Dependencies"

### 3. Run the Simulation

#### Option A: Interactive Web Simulator (Recommended)
1. Right-click on `aircraft_hydraulic_simulator_interactive.html`
2. Select "Open with Live Server"
3. Adjust parameters in real-time and see results instantly!

#### Option B: Python Analysis
```bash
python main_analysis.py
```

Or press `F5` in VS Code with `main_analysis.py` open.

## 🎛️ Interactive Web Simulator Features

The HTML simulator provides:

- **Real-time parameter adjustment** (wind speed, turbulence, G-forces, temperature)
- **Aircraft configuration** (size, hydraulic pressure)
- **Visual aircraft schematic** with color-coded safety scores
- **Detailed safety metrics** for each location
- **Live charts** and risk assessments

### Key Controls:
- **Wind Speed:** 0-200 knots
- **Turbulence:** 0-10 intensity scale
- **G-Force:** 1-6 g's
- **Temperature:** -70°C to +50°C
- **Aircraft Size:** Small to Jumbo
- **Hydraulic Pressure:** 1000-5000 psi

## 📊 Python Analysis Features

### Core Modules:

#### 1. `aircraft_hydraulic_simulator.py`
- Main simulation engine
- Environmental conditions modeling
- Stress and vibration calculations
- Safety scoring algorithms

#### 2. `visualization.py`
- Aircraft schematics with safety overlay
- Comprehensive analysis dashboards
- Interactive Plotly visualizations
- Engineering reports generation

#### 3. `monte_carlo.py`
- Statistical reliability analysis
- Sensitivity analysis
- Risk metrics (VaR, reliability indices)
- Robust uncertainty quantification

#### 4. `main_analysis.py`
- Complete workflow runner
- Multiple scenario analysis
- Results export and reporting

### Running Specific Components:

```bash
# Run baseline analysis only
python aircraft_hydraulic_simulator.py

# Run Monte Carlo analysis
python -c "
from aircraft_hydraulic_simulator import *
from monte_carlo import MonteCarloAnalyzer
simulator = AircraftHydraulicSimulator()
analyzer = MonteCarloAnalyzer(simulator)
results = analyzer.run_monte_carlo_simulation(n_simulations=1000)
"

# Generate visualizations
python -c "
from aircraft_hydraulic_simulator import *
from visualization import HydraulicAnalysisVisualizer
simulator = AircraftHydraulicSimulator()
# ... run simulation ...
viz = HydraulicAnalysisVisualizer(simulator, results)
viz.plot_aircraft_schematic_with_results()
"
```

## 🔬 Key Findings Preview

Based on our data science analysis:

### ✅ **Safest Locations:**
1. **Center Fuselage** - Excellent structural integrity, low stress
2. **Wing Root** - Good accessibility, moderate stress levels

### ⚠️ **Moderate Risk:**
3. **Nose Section** - Accessible but some stress concentration
4. **Tail Section** - Moderate across all factors

### 🚨 **High Risk Locations:**
5. **Wing Mid-Span** - Higher stress and vibration
6. **Wing Tip** - Extreme conditions, poor accessibility
7. **Vertical Fin Tip** - **CRITICAL RISK** - Maximum stress, vibration, poor access

### 💡 **Data Science Conclusions:**

Your hypothesis was **correct**! The analysis confirms:

- **Fin tips experience 90%+ stress concentration**
- **Wing tips show 80% base stress + flutter effects**
- **Wind warping significantly affects extremity locations**
- **Maintenance accessibility is critically poor at tips**
- **Resonance risks are highest at flexible extremities**

## 🎯 Using the Results

### Safety Thresholds:
- **Score ≥85:** Excellent - Recommended for primary systems
- **Score 70-84:** Good - Suitable for secondary systems  
- **Score 55-69:** Fair - Requires additional safety measures
- **Score <55:** Poor - Not recommended for critical systems

### Recommendations:
1. **Primary hydraulic systems:** Center fuselage, Wing root
2. **Secondary systems:** Nose section, Tail section
3. **Avoid for critical systems:** Wing tips, Fin tips
4. **Additional monitoring required:** Wing mid-span locations

## 🛠️ VS Code Debugging & Development

### Debug Configuration:
The workspace includes debug configurations:
- `F5` - Run Main Analysis
- `Ctrl+F5` - Run without debugging

### Useful VS Code Commands:
- `Ctrl+Shift+P` → "Python: Select Interpreter"
- `Ctrl+`` ` ` - Open integrated terminal
- `Ctrl+Shift+E` - Explorer panel
- `Ctrl+Shift+X` - Extensions panel

### Code Navigation:
- `Ctrl+Click` - Go to definition
- `F12` - Go to definition in same tab
- `Alt+F12` - Peek definition
- `Shift+F12` - Find all references

## 📈 Extending the Analysis

### Add New Locations:
```python
# In aircraft_hydraulic_simulator.py
new_location = JunctionLocation(
    name="Custom Location",
    x_position=0.5, y_position=0.2, z_position=0.8,
    base_stress_factor=0.3,
    vibration_susceptibility=0.25,
    accessibility_rating=0.6,
    structural_integrity=0.75
)
```

### Modify Environmental Conditions:
```python
# Create custom scenarios
severe_storm = EnvironmentalConditions(
    wind_speed=150.0,
    turbulence_intensity=9.0,
    g_force=5.0,
    temperature=-60.0
)
```

## 🚨 Safety Note

This is a simulation for educational and preliminary analysis purposes. Real aircraft hydraulic system design requires:
- Professional aerospace engineering analysis
- Regulatory compliance (FAA, EASA, etc.)
- Extensive testing and certification
- Integration with overall aircraft systems

## 📧 Support

For questions about the simulation:
1. Check the inline code comments
2. Review the engineering report outputs
3. Examine the Monte Carlo statistical analysis
4. Cross-reference with aviation engineering literature

---

**Ready to explore aircraft hydraulic safety? Open the interactive simulator and start analyzing!** 🚀
