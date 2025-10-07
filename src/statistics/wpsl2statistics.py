import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.optimize import minimize, curve_fit
from scipy.interpolate import interp1d
import os
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import warnings

# Configure matplotlib for better rendering
# Note: LaTeX rendering can be enabled by uncommenting the following lines
# if LaTeX is installed on your system
# rcParams['text.usetex'] = True
# rcParams['font.family'] = 'serif'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 26,
    'axes.titlesize': 16,
    'axes.labelsize': 22,
    'legend.fontsize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'lines.linewidth': 2,
    'lines.markersize': 6,
})

# Define formats for saving plots
formats = ['pdf', 'png', 'eps']

def apply_tick_scaling(ax, x_scale=1, y_scale=1, x_format='{:.0f}', y_format='{:.0f}'):
    # X-axis scaling
    if x_scale != 1:
        xticks = ax.get_xticks()
        ax.set_xticklabels([x_format.format(tick / x_scale) for tick in xticks])
        xlabel = ax.get_xlabel()
        ax.set_xlabel(f"{xlabel} ($\\times 10^{int(np.log10(x_scale))}$)")
    
    # Y-axis scaling
    if y_scale != 1:
        yticks = ax.get_yticks()
        ax.set_yticklabels([y_format.format(tick / y_scale) for tick in yticks])
        ylabel = ax.get_ylabel()
        ax.set_ylabel(f"{ylabel} ($\\times 10^{int(np.log10(y_scale))}$)")

class WPSL2Statistics:
    """
    Statistical analysis class for percolation simulation data.
    Performs critical point analysis, data collapse, and scaling analysis.
    """
    
    def __init__(self, times: List[int], discard_prob: float):
        """
        Initialize the statistics class with times and discard probability.
        
        Args:
            times: List of time values to analyze
            discard_prob: Discard probability value
        """
        self.times = sorted(times)
        self.discard_prob = discard_prob
        self.data = {}
        self.thermodynamic_averages = {}
        self.first_span_cdf = {}
        
        # Critical point and scaling parameters
        self.p_c = None
        self.nu = None
        self.beta = None
        self.gamma = None
        self.alpha = None
        
        # Create plots directory
        self.plots_dir = f"plots/discard_{discard_prob}"
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # Load data and perform initial calculations
        self._load_data()
        self._calculate_averages()
        self._calculate_cdf()

        # Calculate L
        self.L = {time: np.sqrt(3*time+1) for time in self.times}
        
    def _load_data(self):
        """Load percolation results data for all times."""
        for time in self.times:
            file_path = f"data/percolation_results/time_{time}/discard_{self.discard_prob}/percolation_{time}_discard_{self.discard_prob}.pkl"
            try:
                with open(file_path, 'rb') as f:
                    self.data[time] = pickle.load(f)
                print(f"Loaded data for time {time}")
            except FileNotFoundError:
                print(f"Warning: Data file not found for time {time}")
                continue
    
    def _calculate_averages(self):
        """Calculate averages from thermodynamic sum data."""
        for time in self.times:
            if time not in self.data:
                continue
                
            thermo_data = self.data[time]['thermodynamic_results']
            count = thermo_data['count']
            
            if count == 0:
                print(f"Warning: No percolated lattices for time {time}")
                continue
            
            self.thermodynamic_averages[time] = {
                'p_points': thermo_data['p_points'],
                'entropy': np.array(thermo_data['entropy_sum']) / count,
                'order_parameter': np.array(thermo_data['order_parameter_sum']) / count,
                'susceptibility': np.array(thermo_data['susceptibility_sum']) / count,
                'specific_heat': np.array(thermo_data['specific_heat_sum']) / count,
                'binder_cumulant': np.array(thermo_data['binder_cumulant_sum']) / count
            }
    
    def _calculate_cdf(self):
        """Calculate cumulative density distribution of first span results."""
        for time in self.times:
            if time not in self.data:
                continue
                
            first_span_results = self.data[time]['first_span_results']
            if not first_span_results:
                print(f"Warning: No first span results for time {time}")
                continue
            
            # # Calculate CDF
            # sorted_data = np.sort(first_span_results)
            # n = len(sorted_data)
            # cdf_values = np.arange(1, n + 1) / n
            
            # self.first_span_cdf[time] = {
            #     'values': sorted_data,
            #     'cdf': cdf_values
            # }

            # Calculate CDF
            sorted_data = np.sort(first_span_results)
            n = len(sorted_data)
            cdf_x = np.linspace(0, 1, 100000)
            # For each x in cdf_x, count how many sorted_data <= x, then divide by n
            cdf_y = np.searchsorted(sorted_data, cdf_x, side='right') / n

            self.first_span_cdf[time] = {
                'values': cdf_x,
                'cdf': cdf_y
            }
    
    def _get_timestamp(self) -> str:
        """Get current timestamp for file naming."""
        return datetime.now().strftime("%y%m%d%H%M")
    
    def plot_first_span_cdf(self, xlim: Optional[Tuple[float, float]] = (0, 1), 
                            draw_p_c: Optional[bool] = False,
                            linewidth: float = 2, size: Tuple[int, int] = (8, 6)):
        """Plot cumulative density distribution for all times."""
        plt.figure(figsize=size)
        
        for time in self.times:
            if time in self.first_span_cdf:
                cdf_data = self.first_span_cdf[time]
                plt.plot(cdf_data['values'], cdf_data['cdf'], 
                        label=f'Time = {time}', linewidth=linewidth)
                
        if draw_p_c:
            plt.axvline(self.p_c, color='k', linestyle='--',  # type: ignore
                    label=f'$p_c = {self.p_c:.6f}$')
        
        plt.xlabel(r'Occupation Probability, $p$')
        plt.ylabel(r'Spanning Probability, $W(p)$')
        # plt.title(f'Spanning Probability vs Occupation Probability (discard prob {self.discard_prob})')
        plt.xlim(xlim)  # Set x-axis range from 0 to 1
        plt.ylim(0, 1)  # Set y-axis range from 0 to 1

        # Modify ticks
        # Place 5 ticks on x-axis
        if xlim:
            plt.xticks(np.round(np.linspace(xlim[0], xlim[1], 5), 2))
        # Place 5 ticks on y-axis
        plt.yticks(np.round(np.linspace(0, 1, 5), 2))

        plt.legend()
        plt.grid(False)
        plt.tight_layout()

        for fmt in formats:
            filename = f"SpanningVsOccupation.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return plt
    
    def find_critical_point(self, p_range: Tuple[float, float], n_points: int = 1000,
                            linewidth: float = 2, plot: bool = True):
        """
        Find critical point by minimizing standard deviation among different densities.
        
        Args:
            p_range: Tuple of (min_p, max_p) to search within
            n_points: Number of points to evaluate in the range
            linewidth: Width of lines in the plot
            plot: Whether to create and show plots
        """
        p_candidates = np.linspace(p_range[0], p_range[1], n_points)
        std_devs = []
        
        for p_c_candidate in p_candidates:
            densities = []
            
            for time in self.times:
                if time in self.first_span_cdf:
                    cdf_data = self.first_span_cdf[time]
                    # Interpolate to find density at p_c_candidate
                    interp_func = interp1d(cdf_data['values'], cdf_data['cdf'], 
                                         kind='linear', bounds_error=False, 
                                         fill_value=(0, 1)) # type: ignore
                    density = interp_func(p_c_candidate)
                    if not np.isnan(density):
                        densities.append(density)
            
            if len(densities) > 1:
                std_devs.append(np.std(densities))
            else:
                std_devs.append(np.inf)
        
        # Find minimum standard deviation
        min_idx = np.argmin(std_devs)
        self.p_c = p_candidates[min_idx]
        
        print(f"Critical point found: p_c = {self.p_c:.6f}")
        
        if plot:
            # Plot the standard deviation vs p_c
            plt.figure(figsize=(10, 6))
            plt.plot(p_candidates, std_devs, 'b-', linewidth=linewidth)
            plt.axvline(self.p_c, color='r', linestyle='--', 
                       label=f'$p_c = {self.p_c:.6f}$')
            plt.xlabel(r'$p_c$ candidate')
            plt.ylabel(r'Standard Deviation')
            plt.title(r'Critical Point Determination (discard prob {self.discard_prob})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            filename = f"critical_point_determination_{self._get_timestamp()}.png"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
            plt.show()
        
        return self.p_c
    
    def find_nu_from_cdf(self, height: float, xlim: Optional[Tuple[float, float]] = (0, 1),
                               linewidth: float = 2, plot: bool = True, update_nu: bool = True, 
                               size: Tuple[int, int] = (8, 6)):
        """
        Perform data collapse analysis to find nu.
        
        Args:
            height: Height at which to draw horizontal line for width calculation
            xlim: Optional tuple for x-axis limits
            linewidth: Width of lines in the plot
            plot: Whether to create and show plots
            update_nu: Whether to update the nu value in the class
        """
        if self.p_c is None:
            raise ValueError("Critical point not found. Run find_critical_point first.")
        
        widths = []
        L_values = []
        
        if plot:
            # Plot CDF with horizontal line
            plt.figure(figsize=(12, 8))
        
        for time in self.times:
            if time in self.first_span_cdf:
                cdf_data = self.first_span_cdf[time]
                L = self.L[time]
                
                if plot:
                    plt.plot(cdf_data['values'], cdf_data['cdf'], 
                            label=f'Time = {time}', linewidth=linewidth)
                
                # Find intersections with horizontal line
                interp_func = interp1d(cdf_data['cdf'], cdf_data['values'], 
                                     kind='linear', bounds_error=False)
                intersection_p = interp_func(height)
                
                if not np.isnan(intersection_p):
                    width = abs(intersection_p - self.p_c)
                    widths.append(width)
                    L_values.append(L)
        
        if plot:
            plt.axhline(height, color='r', linestyle='--', alpha=0.7, 
                       label=f'Height = {height}')
            plt.axvline(self.p_c, color='k', linestyle=':', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
            
            plt.xlim(xlim)  # Set x-axis range if provided
            plt.xlabel(r'$p$')
            plt.ylabel(r'$P(p)$')
            plt.title(fr'Data Collapse Analysis - Width Measurement (discard prob {self.discard_prob})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            filename = f"Data Collapse Analysis - Width Measurement_{self._get_timestamp()}.png"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
            plt.show()
        
        nu = 0  # Default value if no widths are found

        # Fit width vs L in log-log space
        if len(widths) > 1:
            log_L = np.log(L_values)
            log_width = np.log(widths)
            
            # Linear fit: log(width) = slope * log(L) + intercept
            coeffs, cov = np.polyfit(log_L, log_width, 1, cov=True)
            slope = coeffs[0]
            slope_err = np.sqrt(cov[0, 0])
            nu = -1.0 / slope
            if update_nu:
                self.nu = nu
            
            if plot:
                plt.figure(figsize=size)
                # plt.loglog(L_values, widths, 'bo', markersize=8, label='Data')
                plt.plot(log_L, log_width, 'bo', markersize=8, label='Data')
                
                # Plot fit line
                L_fit = np.linspace(min(log_L), max(log_L), 100)
                width_fit = slope * L_fit + coeffs[1]
                plt.plot(L_fit, width_fit, 'r-', linewidth=linewidth,
                          label=rf'Fit: slope = {slope:.3f} ± {slope_err:.3f}')
                
                plt.xlabel(r'$\ln{(L)}$')
                plt.ylabel(r'$\ln{(\text{Width})}$')

                # Modify ticks
                # Place 5 ticks on x-axis
                xlim = plt.xlim()  # Get current x-limits
                plt.xticks(np.round(np.linspace(xlim[0], xlim[1], 5), 2))

                # Place 5 ticks on y-axis
                ylim = plt.ylim()  # Get current y-limits
                plt.yticks(np.round(np.linspace(ylim[0], ylim[1], 5), 2))

                # plt.title(fr'Width vs System Size ($\nu = {nu:.3f}$) (discard prob {self.discard_prob})')
                plt.legend()
                plt.grid(False)
                plt.tight_layout()
                
                for fmt in formats:
                    filename = f"nu.{fmt}"
                    plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
                plt.show()
        
        return nu

    # def find_nu_from_susceptibility(self, height: float, xlim: Optional[Tuple[float, float]] = (0, 1),
    #             linewidth: float = 2, plot: bool = True):
    #     """
    #     Perform data collapse analysis to find nu.
        
    #     Args:
    #         height: Height at which to draw horizontal line for width calculation
    #         xlim: Optional tuple for x-axis limits
    #         linewidth: Width of lines in the plot
    #         plot: Whether to create and show plots
    #     """
    #     if self.p_c is None:
    #         raise ValueError("Critical point not found. Run find_critical_point first.")
        
    #     widths = []
    #     L_values = []
        
    #     if plot:
    #         # Plot susceptibility with horizontal line
    #         plt.figure(figsize=(12, 8))
        
    #     for time in self.times:
    #         if time in self.thermodynamic_averages:
    #             susceptibility_data = self.thermodynamic_averages[time]['susceptibility']
    #             p_points = self.thermodynamic_averages[time]['p_points']
    #             L = self.L[time]
                
    #             if plot:
    #                 plt.plot(p_points, susceptibility_data, 
    #                         label=f'Time = {time}', linewidth=linewidth)
                
    #             # Find index of the maximum susceptibility
    #             max_index = np.argmin(susceptibility_data)

    #             # Critical_p from susceptibility
    #             self.p_c = p_points[max_index]
                
    #             # Find intersections with horizontal line
    #             intersection_p = np.interp(height, 
    #                                         susceptibility_data[:max_index], 
    #                                         p_points[:max_index])
                
    #             if not np.isnan(intersection_p):
    #                 width = abs(intersection_p - self.p_c)
    #                 widths.append(width)
    #                 L_values.append(L)
        
    #     if plot:
    #         plt.axhline(height, color='r', linestyle='--', alpha=0.7, 
    #                    label=f'Height = {height}')
    #         plt.axvline(self.p_c, color='k', linestyle=':', alpha=0.7, 
    #                    label=f'$p_c = {self.p_c:.6f}$')
            
    #         plt.xlim(xlim)  # Set x-axis range if provided
    #         plt.xlabel(r'$p$')
    #         plt.ylabel(r'$\chi$')
    #         plt.title(r'Susceptibility Analysis - Width Measurement')
    #         plt.legend()
    #         plt.grid(True, alpha=0.3)
    #         plt.tight_layout()
            
    #         filename = f"susceptibility_width_measurement_{self._get_timestamp()}.png"
    #         plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #         plt.show()
        
    #     # Fit width vs L in log-log space
    #     if len(widths) > 1:
    #         log_L = np.log(L_values)
    #         log_width = np.log(widths)

    #         # Debugging output
    #         print(f"Widths: {widths}")
    #         print(f"L values: {L_values}")
            
    #         # Linear fit: log(width) = slope * log(L) + intercept
    #         coeffs = np.polyfit(log_L, log_width, 1)
    #         slope = coeffs[0]
    #         self.nu = -1.0 / slope
            
    #         if plot:
    #             plt.figure(figsize=(10, 8))
    #             plt.loglog(L_values, widths, 'bo', markersize=8, label='Data')
                
    #             # Plot fit line
    #             L_fit = np.linspace(min(L_values), max(L_values), 100)
    #             width_fit = np.exp(coeffs[1]) * L_fit**slope
    #             plt.loglog(L_fit, width_fit, 'r-', linewidth=linewidth, 
    #                       label=f'Fit: slope = {slope:.3f}')
                
    #             plt.xlabel(r'$L$')
    #             plt.ylabel(r'Width')
    #             plt.title(fr'Width vs System Size ($\nu = {self.nu:.3f}$)')
    #             plt.legend()
    #             plt.grid(True, alpha=0.3)
    #             plt.tight_layout()
                
    #             filename = f"nu_determination_{self._get_timestamp()}.png"
    #             plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #             plt.show()
            
    #         print(f"Critical exponent nu = {self.nu:.6f}")
        
    #     return self.nu
    
    def plot_scaled_cdf(self, xlim: Optional[Tuple[float, float]] = None,
                        linewidth: float = 2, size: Tuple[int, int] = (8, 6)):
        """Plot CDF with scaled x-axis: (p-p_c)*L^(1/nu)."""
        if self.p_c is None or self.nu is None:
            raise ValueError("Critical point and nu not found. Run previous analysis first.")

        plt.figure(figsize=size)
        
        for time in self.times:
            if time in self.first_span_cdf:
                cdf_data = self.first_span_cdf[time]
                # L = self.L[time] ** (1-self.discard_prob)
                L = self.L[time]
                
                # Scale x-axis
                scaled_p = (cdf_data['values'] - self.p_c) * (L**(1/self.nu))
                plt.plot(scaled_p, cdf_data['cdf'], 
                        label=f'Time = {time}', linewidth=linewidth, color='red')
        
        if xlim:
            plt.xlim(xlim)  # Set x-axis range if provided
        plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
        plt.ylabel(r'$W(p)$')

        # Modify ticks
        # Place 5 ticks on x-axis
        if xlim:
            plt.xticks(np.round(np.linspace(xlim[0], xlim[1], 5), 2))
        # Place 5 ticks on y-axis
        ylim = plt.ylim()  # Get current y-limits
        plt.yticks(np.round(np.linspace(ylim[0], ylim[1], 5), 2))

        # plt.title(fr'Data Collapse: Percolation Probability (discard prob {self.discard_prob})')
        # plt.legend()
        plt.grid(False)
        plt.tight_layout()

        formats = ['pdf', 'png', 'eps']

        for fmt in formats:
            filename = f"SpanningCollapsed.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return plt
    
    # def find_beta_from_height_scaling(self, scaled_p_point: float):
    #     """
    #     Find beta from height scaling at a given scaled p point.
        
    #     Args:
    #         scaled_p_point: Point on scaled x-axis to measure heights
    #     """
    #     if self.p_c is None or self.nu is None:
    #         raise ValueError("Critical point and nu not found.")
        
    #     heights = []
    #     L_values = []
        
    #     for time in self.times:
    #         if time in self.first_span_cdf:
    #             cdf_data = self.first_span_cdf[time]
    #             # L = self.L[time] ** (1-self.discard_prob)
    #             L = self.L[time]
                
    #             # Scale x-axis
    #             scaled_p = (cdf_data['values'] - self.p_c) * (L**(1/self.nu))
                
    #             # Interpolate to find height at scaled_p_point
    #             interp_func = interp1d(scaled_p, cdf_data['cdf'], 
    #                                  kind='linear', bounds_error=False)
    #             height = interp_func(scaled_p_point)
                
    #             if not np.isnan(height):
    #                 heights.append(height)
    #                 L_values.append(L)
        
    #     # Fit height vs L in log-log space
    #     if len(heights) > 1:
    #         log_L = np.log(L_values)
    #         log_height = np.log(heights)
            
    #         coeffs = np.polyfit(log_L, log_height, 1)
    #         slope = coeffs[0]
    #         self.beta = -slope * self.nu
            
    #         plt.figure(figsize=(10, 8))
    #         plt.loglog(L_values, heights, 'go', markersize=8, label='Data')
            
    #         # Plot fit line
    #         L_fit = np.linspace(min(L_values), max(L_values), 100)
    #         height_fit = np.exp(coeffs[1]) * L_fit**slope
    #         plt.loglog(L_fit, height_fit, 'r-', linewidth=2, 
    #                   label=f'Fit: slope = {slope:.3f}')
            
    #         plt.xlabel(r'$L$')
    #         plt.ylabel(r'Height')
    #         plt.title(fr'Height vs System Size ($\beta = {self.beta:.3f}$)')
    #         plt.legend()
    #         plt.grid(True, alpha=0.3)
    #         plt.tight_layout()
            
    #         filename = f"beta_determination_{self._get_timestamp()}.png"
    #         plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #         plt.show()
            
    #         print(f"Critical exponent beta = {self.beta:.6f}")
        
    #     return self.beta
    
    # def plot_final_data_collapse(self):
    #     """Plot final data collapse with both axes scaled."""
    #     if self.p_c is None or self.nu is None or self.beta is None:
    #         raise ValueError("All critical parameters not found.")
        
    #     plt.figure(figsize=(12, 8))
        
    #     for time in self.times:
    #         if time in self.first_span_cdf:
    #             cdf_data = self.first_span_cdf[time]
    #             # L = self.L[time] ** (1-self.discard_prob)
    #             L = self.L[time]
                
    #             # Scale both axes
    #             scaled_p = (cdf_data['values'] - self.p_c) * (L**(1/self.nu))
    #             scaled_cdf = cdf_data['cdf'] * (L**(self.beta/self.nu))
    #             plt.plot(scaled_p, scaled_cdf, 
    #                     label=f'Time = {time}', linewidth=2)
        
    #     plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
    #     plt.ylabel(r'$P(p) L^{\beta/\nu}$')
    #     plt.title(r'Final Data Collapse')
    #     plt.legend()
    #     plt.grid(True, alpha=0.3)
    #     plt.tight_layout()
        
    #     filename = f"final_data_collapse_{self._get_timestamp()}.png"
    #     plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #     plt.show()
    #     return filename
    
    def plot_order_parameter(self, xlim: Optional[Tuple[float, float]] = (0, 1),
                             linewidth: float = 2, show_p_c: bool = False, size: Tuple[int, int] = (8, 6),
                             ylim: Optional[Tuple[float, float]] = (0, 1)):
        """Plot order parameter for different times."""
        plt.figure(figsize=size)

        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                plt.plot(data['p_points'], data['order_parameter'], 
                        label=f'Time = {time}', linewidth=linewidth)
        
        if show_p_c and self.p_c is not None:
            plt.axvline(self.p_c, color='k', linestyle='--', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
            
        plt.xlim(xlim)  # Set x-axis range if provided
        plt.ylim(ylim)  # Set y-axis range if provided
        plt.xlabel(r'$p$')
        plt.ylabel(r'Order Parameter')
        # plt.title(fr'Order Parameter vs Probability (discard prob {self.discard_prob})')
        plt.legend()
        plt.grid(False)
        plt.tight_layout()
        
        for fmt in formats:
            filename = f"OrderParameter.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')

        plt.show()
        
        return plt
    
    def plot_order_parameter_with_x_scaled(self, linewidth: float = 2):
        """Plot order parameter with scaled x-axis: (p-p_c)*L^(1/nu)."""
        if self.p_c is None or self.nu is None:
            raise ValueError("Critical point and nu not found. Run previous analysis first.")
        
        plt.figure(figsize=(12, 8))
        
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                # L = self.L[time] ** (1-self.discard_prob)
                L = self.L[time]
                
                # Scale x-axis
                scaled_p = (np.array(data['p_points']) - self.p_c) * (L**(1/self.nu))
                
                plt.plot(scaled_p, data['order_parameter'], 
                        label=f'Time = {time}', linewidth=linewidth)
        
        plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
        plt.ylabel(r'Order Parameter')
        plt.title(fr'Order Parameter vs Scaled Probability (discard prob {self.discard_prob})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f"scaled_order_parameter_{self._get_timestamp()}.png"
        plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return filename
    
    def find_beta_from_order_parameter(self, scaled_p_point: float,
                                             nu: Optional[float] = None,
                                             linewidth: float = 2,
                                             plot: bool = True,
                                             update_beta: bool = True,
                                             size: Tuple[int, int] = (8, 6)):
        """
        Find beta from order parameter height scaling at a given scaled p point.
        
        Args:
            scaled_p_point: Point on scaled x-axis to measure heights
            linewidth: Width of lines in the plot
            plot: Whether to create and show plots
            update_beta: Whether to update the beta value in the class
        """
        if self.p_c is None or self.nu is None:
            raise ValueError("Critical point and nu not found.")
        
        heights = []
        L_values = []

        if nu is None:
            nu = self.nu
        
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                L = self.L[time]
                
                # Scale x-axis
                scaled_p = (np.array(data['p_points']) - self.p_c) * (L**(1/self.nu))
                
                # Interpolate to find height at scaled_p_point
                interp_func = interp1d(scaled_p, data['order_parameter'], 
                                     kind='linear', bounds_error=False)
                height = interp_func(scaled_p_point)
                
                if not np.isnan(height):
                    heights.append(height)
                    L_values.append(L)
        
        beta = 0  # Default value if no heights are found

        # Fit height vs L in log-log space
        if len(heights) > 1:
            log_L = np.log(L_values)
            log_height = np.log(heights)

            coeffs, cov = np.polyfit(log_L, log_height, 1, cov=True)
            slope = coeffs[0]
            slope_err = np.sqrt(cov[0, 0])
            beta = -slope * nu
            if update_beta:
                self.beta = beta

            if plot:
                plt.figure(figsize=size)
                # plt.loglog(L_values, heights, 'go', markersize=8, label='Data')
                plt.plot(log_L, log_height, 'go', markersize=8, label='Data')
                
                # Plot fit line
                L_fit = np.linspace(min(log_L), max(log_L), 100)
                height_fit = slope * L_fit + coeffs[1]
                plt.plot(L_fit, height_fit, 'r-', linewidth=linewidth, 
                          label=rf'Fit: slope = {slope:.3f} ± {slope_err:.3f}')

                plt.xlabel(r'$\ln(L)$')
                plt.ylabel(r'$\ln{(\text{Height})}$')
                # plt.title(fr'Order Parameter Height vs System Size ($\beta = {beta:.3f}$) (discard prob {self.discard_prob})')
                plt.legend()
                plt.grid(False)
                plt.tight_layout()
                
                for fmt in formats:
                    filename = f"beta.{fmt}"
                    plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
                plt.show()
        
        return beta
    
    def plot_scaled_order_parameter(self, xlim: Tuple[float, float] = (-1, 1),
                                            linewidth: float = 2, size: Tuple[int, int] = (8, 6)):
        """Plot final order parameter collapse with both axes scaled."""
        if self.p_c is None or self.nu is None or self.beta is None:
            raise ValueError("All required parameters not found.")

        plt.figure(figsize=size)
        
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                # L = self.L[time] ** (1-self.discard_prob)
                L = self.L[time]
                
                # Scale both axes
                scaled_p = (np.array(data['p_points']) - self.p_c) * (L**(1/self.nu))
                scaled_order_param = np.array(data['order_parameter']) * (L**(self.beta/self.nu))
                
                plt.plot(scaled_p, scaled_order_param, 
                        label=f'Time = {time}', linewidth=linewidth, color='red')
        
        plt.xlim(xlim)  # Set x-axis range if provided
        plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
        plt.ylabel(r'Order Parameter $\times L^{-\beta/\nu}$')

        # Modify ticks
        # Place 5 ticks on x-axis
        plt.xticks(np.round(np.linspace(xlim[0], xlim[1], 5), 2))

        # Place 5 ticks on y-axis
        ylim = plt.ylim()  # Get current y-limits
        plt.yticks(np.round(np.linspace(ylim[0], ylim[1], 5), 2))

        # plt.title(fr'Order Parameter Collapse (discard prob {self.discard_prob})')
        # plt.legend()
        plt.grid(False)
        plt.tight_layout()
        
        for fmt in formats:
            filename = f"OrderParameterCollapsed.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return plt
    
    def plot_susceptibility(self, xlim: Optional[Tuple[float, float]] = (0, 1), linewidth: float = 2, show_p_c: bool = False, 
                            size: Tuple[int, int] = (8, 6)):
        """Plot susceptibility for different times."""
        plt.figure(figsize=size)
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                plt.plot(data['p_points'], data['susceptibility'], 
                        label=f'Time = {time}', linewidth=linewidth)
        
        if show_p_c and self.p_c is not None:
            plt.axvline(self.p_c, color='k', linestyle='--', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
        
        plt.xlim(xlim)  # Set x-axis range if provided
        plt.xlabel(r'$p$')
        plt.ylabel(r'$\chi$')
        # plt.title(fr'Susceptibility vs Probability (discard prob {self.discard_prob})')
        plt.legend()
        plt.grid(False)
        plt.tight_layout()
        
        for fmt in formats:
            filename = f"Susceptibility.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return plt
    
    def find_gamma_from_susceptibility(self, nu: Optional[float] = None,
                                       linewidth: float = 2, 
                                       plot: bool = True, update_gamma: bool = True,
                                       size: Tuple[int, int] = (8, 6)):
        """Find gamma from peak susceptibility scaling."""
        if self.p_c is None or self.nu is None:
            raise ValueError("Critical point and nu not found.")
        
        peak_susceptibilities = []
        L_values = []
        
        if nu is None:
            nu = self.nu

        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                # L = self.L[time] ** (1-self.discard_prob)
                L = self.L[time]
                
                # Interpolate to find susceptibility at p_c
                interp_func = interp1d(data['p_points'], data['susceptibility'], 
                                     kind='linear', bounds_error=False)
                peak_chi = interp_func(self.p_c)

                # peak_chi = np.min(data['susceptibility'])
                
                if not np.isnan(peak_chi):
                    peak_susceptibilities.append(abs(peak_chi))
                    L_values.append(L)
        
        gamma = 0  # Default value if no susceptibilities are found

        # Fit peak susceptibility vs L in log-log space
        if len(peak_susceptibilities) > 1:
            log_L = np.log(L_values)
            log_chi = np.log(peak_susceptibilities)

            coeffs, cov = np.polyfit(log_L, log_chi, 1, cov=True)
            slope = coeffs[0]
            slope_err = np.sqrt(cov[0, 0])
            gamma = slope * nu

            if update_gamma:
                self.gamma = gamma
            
            if plot:
                plt.figure(figsize=size)
                # plt.loglog(L_values, peak_susceptibilities, 'ro', markersize=8, label='Data')
                plt.plot(log_L, log_chi, 'ro', markersize=8, label='Data')
                
                # Plot fit line
                L_fit = np.linspace(min(log_L), max(log_L), 100)
                chi_fit = slope * L_fit + coeffs[1]
                plt.plot(L_fit, chi_fit, 'r-', linewidth=linewidth, 
                          label=rf'slope = {slope:.3f} ± {slope_err:.3f}')
                
                plt.xlabel(r'$\ln{(L)}$')
                plt.ylabel(r'$\ln{(\chi_\text{peak})}$')
                # plt.title(fr'Peak Susceptibility vs System Size ($\gamma = {gamma:.3f}$) (discard prob {self.discard_prob})')
                plt.legend()
                plt.grid(False)
                plt.tight_layout()

                for fmt in formats:
                    filename = f"gamma.{fmt}"
                    plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
                plt.show()
    
        return gamma
    
    # def find_gamma_from_susceptibility_2(self, linewidth: float = 2, plot: bool = True):
    #     """
    #     Find gamma from peak susceptibility scaling.
        
    #     Args:
    #         linewidth: Width of lines in the plot
    #         plot: Whether to create and show plots
    #     """
    #     if self.p_c is None or self.nu is None:
    #         raise ValueError("Critical point and nu not found.")
        
    #     peak_susceptibilities = []
    #     L_values = []
        
    #     for time in self.times:
    #         if time in self.thermodynamic_averages:
    #             data = self.thermodynamic_averages[time]
    #             L = self.L[time]
                
    #             peak_chi = np.min(data['susceptibility'])
                
    #             if not np.isnan(peak_chi):
    #                 peak_susceptibilities.append(abs(peak_chi))
    #                 L_values.append(L)
        
    #     # Fit peak susceptibility vs L in log-log space
    #     if len(peak_susceptibilities) > 1:
    #         log_L = np.log(L_values)
    #         log_chi = np.log(peak_susceptibilities)
            
    #         coeffs = np.polyfit(log_L, log_chi, 1)
    #         slope = coeffs[0]
    #         self.gamma_2 = slope * self.nu
            
    #         if plot:
    #             plt.figure(figsize=(10, 8))
    #             plt.loglog(L_values, peak_susceptibilities, 'ro', markersize=8, label='Data')
                
    #             # Plot fit line
    #             L_fit = np.linspace(min(L_values), max(L_values), 100)
    #             chi_fit = np.exp(coeffs[1]) * L_fit**slope
    #             plt.loglog(L_fit, chi_fit, 'r-', linewidth=linewidth, 
    #                       label=f'Fit: slope = {slope:.3f}')
                
    #             plt.xlabel(r'$L$')
    #             plt.ylabel(r'$\chi_{peak}$')
    #             plt.title(fr'Peak Susceptibility vs System Size ($\gamma = {self.gamma_2:.3f}$)')
    #             plt.legend()
    #             plt.grid(True, alpha=0.3)
    #             plt.tight_layout()
                
    #             filename = f"gamma_determination_{self._get_timestamp()}.png"
    #             plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #             plt.show()
        
    #     print(f"Critical exponent gamma = {self.gamma_2:.6f}")
    
    #     return self.gamma_2
    
    def plot_scaled_susceptibility(self, xlim: Optional[Tuple[float, float]] = (-4, 4), 
                                   linewidth: float = 2, size: Tuple[int, int] = (8, 6)):
        """Plot scaled susceptibility: chi*L^(-gamma/nu) vs (p-p_c)*L^(1/nu)."""
        if self.p_c is None or self.nu is None or self.gamma is None:
            raise ValueError("All required parameters not found.")

        plt.figure(figsize=size)
        
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                # L = self.L[time] ** (1-self.discard_prob)
                L = self.L[time]
                
                # Scale both axes
                scaled_p = (np.array(data['p_points']) - self.p_c) * (L**(1/self.nu))
                scaled_chi = data['susceptibility'] * (L**(-self.gamma/self.nu))
                
                plt.plot(scaled_p, scaled_chi, 
                        label=f'$time = {int(time)}$', linewidth=linewidth, color='red')
        
        plt.xlim(xlim)  # Set x-axis range if provided
        plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
        plt.ylabel(r'$\chi L^{-\gamma/\nu}$')

        # Modify ticks
        # Place 5 ticks on x-axis
        plt.xticks(np.round(np.linspace(xlim[0], xlim[1], 5), 2))
        # Place 5 ticks on y-axis
        ylim = plt.ylim()  # Get current y-limits
        plt.yticks(np.round(np.linspace(ylim[0], ylim[1], 5), 2))

        # plt.title(fr'Susceptibility Collapsed (discard prob {self.discard_prob})')
        # plt.legend()
        plt.grid(False)
        plt.tight_layout()
        
        for fmt in formats:
            filename = f"SusceptibilityCollapsed.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')

        plt.show()
        
        return plt
    
    # def plot_scaled_susceptibility_2(self):
    #     """Plot scaled susceptibility: chi*L^(-gamma/nu) vs (p-p_c)*L^(1/nu)."""
    #     if self.p_c is None or self.nu is None or self.gamma_2 is None:
    #         raise ValueError("All required parameters not found.")
        
    #     plt.figure(figsize=(12, 8))
        
    #     for time in self.times:
    #         if time in self.thermodynamic_averages:
    #             data = self.thermodynamic_averages[time]
    #             # L = self.L[time] ** (1-self.discard_prob)
    #             L = self.L[time]
                
    #             # Scale both axes
    #             scaled_p = (np.array(data['p_points']) - self.p_c) * (L**(1/self.nu))
    #             scaled_chi = data['susceptibility'] * (L**(-self.gamma_2/self.nu))
                
    #             plt.plot(scaled_p, scaled_chi, 
    #                     label=f'$L = {int(L)}$', linewidth=2)
        
    #     plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
    #     plt.ylabel(r'$\chi L^{-\gamma/\nu}$')
    #     plt.title(r'Scaled Susceptibility')
    #     plt.legend()
    #     plt.grid(True, alpha=0.3)
    #     plt.tight_layout()
        
    #     filename = f"scaled_susceptibility_{self._get_timestamp()}.png"
    #     plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #     plt.show()
        
    #     return filename
    
    def plot_entropy(self, xlim: Optional[Tuple[float, float]] = (0, 1), 
                     linewidth: float = 2, show_p_c: bool = True, size: Tuple[int, int] = (8, 6)):
        """Plot entropy for different times."""
        plt.figure(figsize=size)
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                plt.plot(1 - data['p_points'], data['entropy'], 
                        label=f'Time = {time}', linewidth=linewidth)
        
        if self.p_c is not None and show_p_c:
            plt.axvline(1 - self.p_c, color='k', linestyle='--', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
        
        plt.xlim(xlim)  # Set x-axis range if provided
        plt.xlabel(r'$1-p$')
        plt.ylabel(r'Entropy, $H$')
        # plt.title(fr'Entropy vs Probability (discard prob {self.discard_prob})')
        plt.legend()
        plt.grid(False)
        plt.tight_layout()
        
        for fmt in formats:
            filename = f"Entropy.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')

        plt.show()

        return plt

    def plot_specific_heat(self, xlim: Optional[Tuple[float, float]] = (0, 1),
                             linewidth: float = 2, show_p_c: bool = True, size: Tuple[int, int] = (8, 6),
                             ylim: Optional[Tuple[float, float]] = None):
        """Plot specific heat for different times."""
        plt.figure(figsize=size)
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                plt.plot(data['p_points'], data['specific_heat'], 
                        label=f'Time = {time}', linewidth=linewidth)
        
        if self.p_c is not None and show_p_c:
            plt.axvline(self.p_c, color='k', linestyle='--', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
        
        plt.xlim(xlim)  # Set x-axis range if provided
        if ylim is not None:
            plt.ylim(ylim)  # Set y-axis range if provided
        plt.xlabel(r'$p$')
        plt.ylabel(r'Specific Heat, $C$')
        # plt.title(fr'Specific Heat vs Probability (discard prob {self.discard_prob})')

        # Modify ticks
        plt.xticks(np.round(np.linspace(xlim[0], xlim[1], 5), 2)) # type: ignore
        if ylim is not None:
            plt.yticks(np.round(np.linspace(ylim[0], ylim[1], 5), 2))
        else:
            # Round y-ticks to 2 decimal places
            # Determine y-limits from data
            y_min, y_max = plt.ylim()
            plt.yticks(np.round(np.linspace(y_min, y_max, 5), 2))

        plt.legend()
        plt.grid(False)
        plt.tight_layout()

        for fmt in formats:
            filename = f"SpecificHeat.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()

        return plt

    def find_alpha_from_specific_heat(self, nu: Optional[float] = None, plot: bool = True, update_alpha: bool = True, size: Tuple[int, int] = (8, 6)):
        """Find alpha from peak specific heat scaling."""
        if self.p_c is None or self.nu is None:
            raise ValueError("Critical point and nu not found.")
        
        peak_specific_heats = []
        L_values = []

        if nu is None:
            nu = self.nu
        
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                L = self.L[time]
                
                # Interpolate to find specific heat at p_c
                interp_func = interp1d(data['p_points'], data['specific_heat'], 
                                     kind='linear', bounds_error=False)
                peak_C = interp_func(self.p_c)
                
                if not np.isnan(peak_C):
                    peak_specific_heats.append(abs(peak_C))
                    L_values.append(L)
        
        alpha = 0  # Default value if no specific heats are found

        # Fit peak specific heat vs L in log-log space
        if len(peak_specific_heats) > 1:
            log_L = np.log(L_values)
            log_C = np.log(peak_specific_heats)

            coeffs, cov = np.polyfit(log_L, log_C, 1, cov=True)
            slope = coeffs[0]
            slope_err = np.sqrt(cov[0, 0])
            alpha = slope * nu
            if update_alpha:
                self.alpha = alpha
            
            if plot:
                plt.figure(figsize=size)
                plt.plot(log_L, log_C, 'mo', markersize=8, label='Data')
                # plt.loglog(L_values, peak_specific_heats, 'mo', markersize=8, label='Data')
                # Plot fit line
                L_fit = np.linspace(min(log_L), max(log_L), 100)
                # C_fit = np.exp(coeffs[1]) * L_fit**slope
                C_fit = slope*L_fit + coeffs[1]
                plt.plot(L_fit, C_fit, 'r-', linewidth=2, 
                          label=rf'Fit: slope = {slope:.3f} ± {slope_err:.3f}')

                plt.xlabel(r'$\ln{(L)}$')
                plt.ylabel(r'$\ln{(C_\text{peak})}$')

                # Modify ticks
                # Show 1 float point after the decimal
                plt.xticks(np.round(np.linspace(min(log_L), max(log_L), 5), 1))
                plt.yticks(np.round(np.linspace(min(log_C), max(log_C), 5), 2))

                # plt.title(fr'Peak Specific Heat vs System Size ($\alpha = {alpha:.3f}$) (discard prob {self.discard_prob})')
                plt.legend()
                plt.grid(False)
                plt.tight_layout()
                
                for fmt in formats:
                    filename = f"alpha.{fmt}"
                    plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')

                plt.show()
    
        return alpha
    
    # def find_alpha_from_specific_heat_2(self, plot: bool = True):
    #     """
    #     Find alpha from peak specific heat scaling.
        
    #     Args:
    #         plot: Whether to create and show plots
    #     """
    #     if self.p_c is None or self.nu is None:
    #         raise ValueError("Critical point and nu not found.")
        
    #     peak_specific_heats = []
    #     L_values = []
        
    #     for time in self.times:
    #         if time in self.thermodynamic_averages:
    #             data = self.thermodynamic_averages[time]
    #             L = self.L[time]
                
    #             peak_C = np.max(data['specific_heat'])
                
    #             if not np.isnan(peak_C):
    #                 peak_specific_heats.append(abs(peak_C))
    #                 L_values.append(L)
        
    #     # Fit peak specific heat vs L in log-log space
    #     if len(peak_specific_heats) > 1:
    #         log_L = np.log(L_values)
    #         log_C = np.log(peak_specific_heats)
            
    #         coeffs = np.polyfit(log_L, log_C, 1)
    #         slope = coeffs[0]
    #         self.alpha_2 = slope * self.nu
            
    #         if plot:
    #             plt.figure(figsize=(10, 8))
    #             plt.loglog(L_values, peak_specific_heats, 'mo', markersize=8, label='Data')
                
    #             # Plot fit line
    #             L_fit = np.linspace(min(L_values), max(L_values), 100)
    #             C_fit = np.exp(coeffs[1]) * L_fit**slope
    #             plt.loglog(L_fit, C_fit, 'r-', linewidth=2, 
    #                       label=f'Fit: slope = {slope:.3f}')
                
    #             plt.xlabel(r'$L$')
    #             plt.ylabel(r'$C_{peak}$')
    #             plt.title(fr'Peak Specific Heat vs System Size ($\alpha = {self.alpha_2:.3f}$)')
    #             plt.legend()
    #             plt.grid(True, alpha=0.3)
    #             plt.tight_layout()
                
    #             filename = f"alpha_determination_{self._get_timestamp()}.png"
    #             plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #             plt.show()
        
    #     print(f"Critical exponent alpha = {self.alpha_2:.6f}")
    
    #     return self.alpha_2
    
    def plot_scaled_specific_heat(self, xlim: Optional[Tuple[float, float]] = (-4, 4),
                                   linewidth: float = 2, size: Tuple[int, int] = (8, 6)):
        """Plot scaled specific heat: C*L^(-alpha/nu) vs (p-p_c)*L^(1/nu)."""
        if self.p_c is None or self.nu is None or self.alpha is None:
            raise ValueError("All required parameters not found.")

        plt.figure(figsize=size)
        
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                # L = self.L[time] ** (1-self.discard_prob)
                L = self.L[time]
                
                # Scale both axes
                scaled_p = (np.array(data['p_points']) - self.p_c) * (L**(1/self.nu))
                scaled_C = data['specific_heat'] * (L**(-self.alpha/self.nu))
                
                plt.plot(scaled_p, scaled_C, 
                        label=f'$t = {time}$', linewidth=linewidth, color='red')

        plt.xlim(xlim)  # Set x-axis range if provided
        plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
        plt.ylabel(r'$C L^{-\alpha/\nu}$')

        # plt.title(fr'Scaled Specific Heat (discard prob {self.discard_prob})')
        # plt.legend()
        plt.grid(False)
        plt.tight_layout()
        
        for fmt in formats:
            filename = f"SpecificHeatCollapsed.{fmt}"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return plt
    
    # def plot_scaled_specific_heat_2(self):
    #     """Plot scaled specific heat: C*L^(-alpha/nu) vs (p-p_c)*L^(1/nu)."""
    #     if self.p_c is None or self.nu is None or self.alpha_2 is None:
    #         raise ValueError("All required parameters not found.")
        
    #     plt.figure(figsize=(12, 8))
        
    #     for time in self.times:
    #         if time in self.thermodynamic_averages:
    #             data = self.thermodynamic_averages[time]
    #             # L = self.L[time] ** (1-self.discard_prob)
    #             L = self.L[time]
                
    #             # Scale both axes
    #             scaled_p = (np.array(data['p_points']) - self.p_c) * (L**(1/self.nu))
    #             scaled_C = data['specific_heat'] * (L**(-self.alpha_2/self.nu))
                
    #             plt.plot(scaled_p, scaled_C, 
    #                     label=f'$L = {int(L)}$', linewidth=2)
        
    #     plt.xlabel(r'$(p - p_c) L^{1/\nu}$')
    #     plt.ylabel(r'$C L^{-\alpha/\nu}$')
    #     plt.title(r'Scaled Specific Heat')
    #     plt.legend()
    #     plt.grid(True, alpha=0.3)
    #     plt.tight_layout()
        
    #     filename = f"scaled_specific_heat_{self._get_timestamp()}.png"
    #     plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
    #     plt.show()
        
    #     return filename
    
    def plot_binder_cumulant(self, xlim: Optional[Tuple[float, float]] = (0, 1),
                             linewidth: float = 2, show_p_c: bool = False):
        """Plot Binder cumulant for different times."""
        plt.figure(figsize=(12, 8))
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]
                plt.plot(data['p_points'], data['binder_cumulant'], 
                        label=f'Time = {time}', linewidth=linewidth)
        
        if self.p_c is not None and show_p_c:
            plt.axvline(self.p_c, color='k', linestyle='--', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
        
        plt.xlim(xlim)  # Set x-axis range if provided
        plt.xlabel(r'$p$')
        plt.ylabel(r'$U$')
        plt.title(fr'Binder Cumulant vs Probability (discard prob {self.discard_prob})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f"binder_cumulant_{self._get_timestamp()}.png"
        plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return filename
    
    # Find critical point from Binder cumulant graph by locating the point where standard deviation is minimized.
    def find_critical_point_from_binder(self, p_range: Tuple[float, float], n_points: int = 1000, plot: bool = True):
        """
        Find critical point from Binder cumulant graph by minimizing standard deviation.
        
        Args:
            p_range: Tuple of (min_p, max_p) to search within
            n_points: Number of points to evaluate in the range
            plot: Whether to create and show plots
        """
        p_candidates = np.linspace(p_range[0], p_range[1], n_points)
        std_devs = []
        
        for p_c_candidate in p_candidates:
            cumulants = []
            
            for time in self.times:
                if time in self.thermodynamic_averages:
                    data = self.thermodynamic_averages[time]
                    interp_func = interp1d(data['p_points'], data['binder_cumulant'], 
                                         kind='linear', bounds_error=False, 
                                         fill_value=(0, 1))
                    cumulant = interp_func(p_c_candidate)
                    if not np.isnan(cumulant):
                        cumulants.append(cumulant)
            if len(cumulants) > 1:
                std_devs.append(np.std(cumulants))
            else:
                std_devs.append(np.inf)

        # Find minimum standard deviation
        min_idx = np.argmin(std_devs)
        self.p_c = p_candidates[min_idx]
        print(f"Critical point found from Binder cumulant: p_c = {self.p_c:.6f}")
        
        if plot:
            # Plot the standard deviation vs p_c
            plt.figure(figsize=(10, 6))
            plt.plot(p_candidates, std_devs, 'b-', linewidth=2)
            plt.axvline(self.p_c, color='r', linestyle='--', 
                       label=f'$p_c = {self.p_c:.6f}$')
            plt.xlabel(r'$p_c$ candidate')
            plt.ylabel(r'Standard Deviation')
            plt.title(fr'Critical Point Determination from Binder Cumulant (discard prob {self.discard_prob})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            filename = f"critical_point_from_binder_{self._get_timestamp()}.png"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
            plt.show()

        return self.p_c
    
    def print_summary(self):
        """Print summary of all calculated critical exponents."""
        print("\n" + "="*50)
        print("CRITICAL EXPONENTS SUMMARY")
        print("="*50)
        
        if self.p_c is not None:
            print(f"Critical point: p_c = {self.p_c:.6f}")
        
        if self.nu is not None:
            print(f"ν = {self.nu:.6f}")
        
        if self.beta is not None:
            print(f"Order parameter exponent: β = {self.beta:.6f}")
        
        if self.gamma is not None:
            print(f"Susceptibility exponent: γ = {self.gamma:.6f}")
        
        if self.alpha is not None:
            print(f"Specific heat exponent: α = {self.alpha:.6f}")

        if self.beta and self.gamma and self.alpha:
            print(f"α + 2β + γ = {self.alpha + 2*self.beta + self.gamma:.6f}")
        
        print("="*50)
    
    def find_nu_from_cdf_for_range_of_heights(self, height_range: Tuple[float, float], num_of_points: int):
        """
        Calculate nu from CDF for a range of height values.
        
        Args:
            height_range: Tuple of (min_height, max_height) to evaluate
            num_of_points: Number of points to evaluate in the range
            
        Returns:
            Tuple containing (heights, nu_values)
        """
        if self.p_c is None:
            raise ValueError("Critical point not found. Run find_critical_point first.")
        
        heights = np.linspace(height_range[0], height_range[1], num_of_points)
        nu_values = []
        
        for height in heights:
            # Call data_collapse_analysis with plot=False to suppress plotting
            nu = self.find_nu_from_cdf(height, plot=False)
            nu_values.append(nu)
            print(f"Height: {height:.4f}, Nu: {nu:.6f}")
        
        return heights, nu_values
    
    def find_nu_from_binder(self, height: float, xlim: Optional[Tuple[float, float]] = (0, 1),
                               linewidth: float = 2, plot: bool = True, update_nu: bool = True):
        """
        Perform data collapse analysis to find nu.
        
        Args:
            height: Height at which to draw horizontal line for width calculation
            xlim: Optional tuple for x-axis limits
            linewidth: Width of lines in the plot
            plot: Whether to create and show plots
            update_nu: Whether to update the nu value in the class
        """
        if self.p_c is None:
            raise ValueError("Critical point not found. Run find_critical_point first.")
        
        widths = []
        L_values = []
        
        if plot:
            # Plot CDF with horizontal line
            plt.figure(figsize=(12, 8))
        
        for time in self.times:
            if time in self.thermodynamic_averages:
                data = self.thermodynamic_averages[time]['binder_cumulant']
                p_values = self.thermodynamic_averages[time]['p_points']
                L = self.L[time]
                
                if plot:
                    plt.plot(p_values, data, 
                            label=f'Time = {time}', linewidth=linewidth)
                    
                # Find index  for which binder is minimum
                min_index = np.argmin(data)
                
                # Find intersections with horizontal line
                interp_func = interp1d(data[min_index:], p_values[min_index:], 
                                     kind='linear', bounds_error=False)
                intersection_p = interp_func(height)
                
                if not np.isnan(intersection_p):
                    width = abs(intersection_p - self.p_c)
                    widths.append(width)
                    L_values.append(L)
        
        if plot:
            plt.axhline(height, color='r', linestyle='--', alpha=0.7, 
                       label=f'Height = {height}')
            plt.axvline(self.p_c, color='k', linestyle=':', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
            
            plt.xlim(xlim)  # Set x-axis range if provided
            plt.xlabel(r'$p$')
            plt.ylabel(r'$P(p)$')
            plt.title(fr'Data Collapse Analysis - Width Measurement (discard prob {self.discard_prob})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            filename = f"Data Collapse Analysis - Width Measurement_{self._get_timestamp()}.png"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
            plt.show()
        
        nu = 0  # Default value if no widths are found

        # Fit width vs L in log-log space
        if len(widths) > 1:
            log_L = np.log(L_values)
            log_width = np.log(widths)
            
            # Linear fit: log(width) = slope * log(L) + intercept
            coeffs, cov = np.polyfit(log_L, log_width, 1, cov=True)
            slope = coeffs[0]
            slope_err = np.sqrt(cov[0, 0])
            nu = -1.0 / slope
            if update_nu:
                self.nu = nu
            
            if plot:
                plt.figure(figsize=(10, 8))
                plt.loglog(L_values, widths, 'bo', markersize=8, label='Data')
                
                # Plot fit line
                L_fit = np.linspace(min(L_values), max(L_values), 100)
                width_fit = np.exp(coeffs[1]) * L_fit**slope
                plt.loglog(L_fit, width_fit, 'r-', linewidth=linewidth, 
                          label=rf'Fit: slope = {slope:.3f} ± {slope_err:.3f}')
                
                plt.xlabel(r'$L$')
                plt.ylabel(r'Width')
                plt.title(fr'Width vs System Size ($\nu = {nu:.3f}$) (discard prob {self.discard_prob})')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                filename = f"nu_determination_{self._get_timestamp()}.png"
                plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
                plt.show()
        
        return nu
    
    def find_nu_from_binder_for_range_of_heights(self, height_range: Tuple[float, float], 
                                            num_of_points: int = 1000):
        """
        Calculate nu from Binder cumulant for a range of height values.
        
        Args:
            height_range: Tuple of (min_height, max_height) to evaluate
            num_of_points: Number of points to evaluate in the range
            
        Returns:
            Tuple containing (heights, nu_values)
        """
        heights = np.linspace(height_range[0], height_range[1], num_of_points)
        nu_values = []
        
        for height in heights:
            nu = self.find_nu_from_binder(height, plot=False)
            nu_values.append(nu)
            print(f"Height: {height:.4f}, Nu: {nu:.6f}")
        
        return heights, nu_values
    
    def find_alpha_for_nu_values(self, nu_values: List[float]):
        """
        Find alpha for a list of nu values.
        
        Args:
            nu_values: List of nu values to evaluate
            plot: Whether to create and show plots
            
        Returns:
            List of alpha values corresponding to the provided nu values
        """
        if self.p_c is None:
            raise ValueError("Critical point not found. Run find_critical_point first.")
        
        alpha_values = []
        
        for nu in nu_values:
            # Call find_alpha_from_specific_heat with plot=False to suppress plotting
            alpha = self.find_alpha_from_specific_heat(nu=nu, plot=False, update_alpha=False)
            alpha_values.append(alpha)
            print(f"Nu: {nu:.4f}, Alpha: {alpha:.6f}")
        
        return alpha_values
    
    def find_gamma_for_nu_values(self, nu_values: List[float]):
        """
        Find gamma for a list of nu values.
        
        Args:
            nu_values: List of nu values to evaluate
            plot: Whether to create and show plots
            
        Returns:
            List of gamma values corresponding to the provided nu values
        """
        if self.p_c is None:
            raise ValueError("Critical point not found. Run find_critical_point first.")
        
        gamma_values = []
        
        for nu in nu_values:
            # Call find_gamma_from_susceptibility with plot=False to suppress plotting
            gamma = self.find_gamma_from_susceptibility(nu=nu, plot=False, update_gamma=False)
            gamma_values.append(gamma)
            print(f"Nu: {nu:.4f}, Gamma: {gamma:.6f}")
        
        return gamma_values
    
    def find_beta_for_nu_values(self, scaled_p_point: float, nu_values: List[float]):
        """
        Find beta for a list of nu values.
        
        Args:
            nu_values: List of nu values to evaluate
            plot: Whether to create and show plots
            
        Returns:
            List of beta values corresponding to the provided nu values
        """
        if self.p_c is None:
            raise ValueError("Critical point not found. Run find_critical_point first.")
        
        beta_values = []
        
        for nu in nu_values:
            # Call find_beta_from_order_parameter with plot=False to suppress plotting
            beta = self.find_beta_from_order_parameter(scaled_p_point=scaled_p_point, nu=nu, plot=False, update_beta=False)
            beta_values.append(beta)
            print(f"Nu: {nu:.4f}, Beta: {beta:.6f}")
        
        return beta_values
    
    def find_best_nu_from_cdf(self, height_range: Tuple[float, float], scaled_p_point: float = 2.5, 
                              num_of_points: int = 1000, plot: bool = True):
        """
        Find the best nu value by evaluating CDF for a range of heights.
        
        Args:
            height_range: Tuple of (min_height, max_height) to evaluate
            num_of_points: Number of points to evaluate in the range
            plot: Whether to create and show plots
            
        Returns:
            Best nu value found
        """
        heights, nu_values = self.find_nu_from_cdf_for_range_of_heights(height_range, num_of_points)

        # For each nu_values calculate all other critical exponents
        alpha_values = self.find_alpha_for_nu_values(nu_values)
        gamma_values = self.find_gamma_for_nu_values(nu_values)
        beta_values = self.find_beta_for_nu_values(scaled_p_point=0.25, nu_values=nu_values)

        # Standard deviations at scaled_p_point
        order_param_std = []
        susceptibility_std = []
        specific_heat_std = []

        for height, nu, alpha, gamma, beta in zip(heights, nu_values, alpha_values, gamma_values, beta_values):
            scaled_op = []
            scaled_sus = []
            scaled_sh = []

            for time in self.times:
                if time in self.thermodynamic_averages:
                    data = self.thermodynamic_averages[time]
                    L = self.L[time]
                    
                    # Scale both axes
                    scaled_p = (data['p_points'] - self.p_c) * (L**(1/nu))
                    scaled_order_param = data['order_parameter'] * (L**(-beta/nu))
                    scaled_susceptibility = data['susceptibility'] * (L**(-gamma/nu))
                    scaled_specific_heat = data['specific_heat'] * (L**(-alpha/nu))

                    # Use interpolation to find values at scaled_p_point
                    interp_order_param = interp1d(scaled_p, scaled_order_param,
                                                  kind='linear', bounds_error=False)
                    interp_susceptibility = interp1d(scaled_p, scaled_susceptibility,
                                                      kind='linear', bounds_error=False)
                    interp_specific_heat = interp1d(scaled_p, scaled_specific_heat,
                                                      kind='linear', bounds_error=False)
                    # Get the values at the scaled_p_point
                    scaled_op.append(interp_order_param(scaled_p_point))
                    scaled_sus.append(interp_susceptibility(scaled_p_point))
                    scaled_sh.append(interp_specific_heat(scaled_p_point))

            # Calculate standard deviations
            if scaled_op:
                order_param_std.append(np.std(scaled_op))
            else:
                order_param_std.append(np.nan)

            if scaled_sus:
                susceptibility_std.append(np.std(scaled_sus))
            else:
                susceptibility_std.append(np.nan)
            
            if scaled_sh:
                specific_heat_std.append(np.std(scaled_sh))
            else:
                specific_heat_std.append(np.nan)

        # Find three best nu based on minimum standard deviation of order parameter, susceptibility, and specific heat
        best_nu_idx_order_param = np.argmin(order_param_std)
        best_nu_idx_susceptibility = np.argmin(susceptibility_std)
        best_nu_idx_specific_heat = np.argmin(specific_heat_std)
        best_nu_order_param = nu_values[best_nu_idx_order_param]
        best_nu_susceptibility = nu_values[best_nu_idx_susceptibility]
        best_nu_specific_heat = nu_values[best_nu_idx_specific_heat]

        if plot:
            # Plot the results
            plt.figure(figsize=(12, 8))
            plt.plot(heights, nu_values, 'bo-', label='Nu Values', linewidth=2)
            plt.axvline(heights[best_nu_idx_order_param], color='r', linestyle='--', 
                       label=f'Best Nu (Order Param): {best_nu_order_param:.4f}')
            plt.axvline(heights[best_nu_idx_susceptibility], color='g', linestyle='--', 
                       label=f'Best Nu (Susceptibility): {best_nu_susceptibility:.4f}')
            plt.axvline(heights[best_nu_idx_specific_heat], color='m', linestyle='--', 
                       label=f'Best Nu (Specific Heat): {best_nu_specific_heat:.4f}')
            
            plt.xlabel('Height')
            plt.ylabel('Nu')
            plt.title(f'Nu values at different heights (discard prob {self.discard_prob})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            filename = f"nu_values_at_different_heights_{self._get_timestamp()}.png"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
            plt.show()

        if plot:
            # Plot three standard deviations
            plt.figure(figsize=(12, 8))
            plt.plot(heights, order_param_std, 'bo-', label='Order Parameter Std', linewidth=2)
            plt.plot(heights, susceptibility_std, 'go-', label='Susceptibility Std', linewidth=2)
            plt.plot(heights, specific_heat_std, 'mo-', label='Specific Heat Std', linewidth=2)
            plt.axvline(heights[best_nu_idx_order_param], color='r', linestyle='--', 
                       label=f'Best Nu (Order Param): {best_nu_order_param:.4f}')
            plt.axvline(heights[best_nu_idx_susceptibility], color='g', linestyle='--', 
                       label=f'Best Nu (Susceptibility): {best_nu_susceptibility:.4f}')
            plt.axvline(heights[best_nu_idx_specific_heat], color='m', linestyle='--', 
                       label=f'Best Nu (Specific Heat): {best_nu_specific_heat:.4f}')
            plt.xlabel('Height')
            plt.ylabel('Standard Deviation')
            plt.title(f'Standard Deviations of Critical Exponents (discard prob {self.discard_prob})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            filename = f"std_devs_nu_determination_{self._get_timestamp()}.png"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
            plt.show()

        print(f"Best Nu (Order Parameter): {best_nu_order_param:.6f} found at height {heights[best_nu_idx_order_param]:.4f}")
        print(f"Best Nu (Susceptibility): {best_nu_susceptibility:.6f} found at height {heights[best_nu_idx_susceptibility]:.4f}")
        print(f"Best Nu (Specific Heat): {best_nu_specific_heat:.6f} found at height {heights[best_nu_idx_specific_heat]:.4f}")

        # Return the best nu and height values
        return (best_nu_order_param, heights[best_nu_idx_order_param]), \
                (best_nu_susceptibility, heights[best_nu_idx_susceptibility]), \
                (best_nu_specific_heat, heights[best_nu_idx_specific_heat])
    
    def find_best_nu_from_cdf_2(self, height_range: Tuple[float, float],
                              num_of_points: int = 1000, plot: bool = True):
        """
        Find the best nu value by evaluating Rushbrooke for a range of heights.
        
        Args:
            height_range: Tuple of (min_height, max_height) to evaluate
            num_of_points: Number of points to evaluate in the range
            plot: Whether to create and show plots
            
        Returns:
            Best nu value found
        """
        heights, nu_values = self.find_nu_from_cdf_for_range_of_heights(height_range, num_of_points)

        # For each nu_values calculate all other critical exponents
        alpha_values = self.find_alpha_for_nu_values(nu_values)
        gamma_values = self.find_gamma_for_nu_values(nu_values)
        beta_values = self.find_beta_for_nu_values(scaled_p_point=0.25, nu_values=nu_values)

        # Rushbrooke Values
        rushbrooke_values = np.array(alpha_values) + 2 * np.array(beta_values) + np.array(gamma_values)

        # Find the best nu based on minimum Rushbrooke value
        best_nu_idx = np.argmin(rushbrooke_values)
        best_nu = nu_values[best_nu_idx]
        best_height = heights[best_nu_idx]

        print(f"Best Nu: {best_nu:.6f} found at height {best_height:.4f}, Rushbrooke Value: {rushbrooke_values[best_nu_idx]:.6f}")

        if plot:
            # Plot the results
            plt.figure(figsize=(12, 8))
            plt.plot(heights, rushbrooke_values, 'bo-', label='Rushbrooke Values', linewidth=2)
            plt.axvline(heights[best_nu_idx], color='r', linestyle='--', 
                       label=f'Best Nu: {best_nu:.4f} at Height: {best_height:.4f}')
            
            plt.xlabel('Height')
            plt.ylabel('Rushbrooke Value')
            plt.title(f'Rushbrooke Values at different heights (discard prob {self.discard_prob})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            filename = f"rushbrooke_values_at_different_heights_{self._get_timestamp()}.png"
            plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
            plt.show()
    
    def plot_order_parameter_and_entropy(self, time: int, xlim: Optional[Tuple[float, float]] = (0, 1),
                                         linewidth: float = 1, show_p_c: bool = True):
        """Plot order parameter and entropy for a specific time on the same figure with same y-axis."""
        if time not in self.thermodynamic_averages:
            raise ValueError(f"No data available for time {time}")
        
        data = self.thermodynamic_averages[time]
        
        plt.figure(figsize=(12, 8))
        
        # Plot order parameter
        plt.plot(1-np.array(data['p_points']), data['order_parameter'], 
                 label='Order Parameter', linewidth=linewidth)
        
        # Plot entropy vs (1-p)
        plt.plot(1-np.array(data['p_points']), data['entropy']/max(data['entropy']), 
                 label='Entropy', linewidth=linewidth)
        
        # Add critical point line if requested
        if self.p_c is not None and show_p_c:
            plt.axvline(self.p_c, color='k', linestyle='--', alpha=0.7, 
                       label=f'$p_c = {self.p_c:.6f}$')
        
        # Set x-axis limits
        if xlim:
            plt.xlim(xlim)

        plt.xlabel(r'$1-p$')
        plt.ylabel(r'Value')
        # plt.title(f'Order Parameter and Entropy vs Occupation Probability (Time = {time}) (discard prob = {self.discard_prob})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f"order_parameter_and_entropy_time_{time}.pdf"
        plt.savefig(os.path.join(self.plots_dir, filename), dpi=300, bbox_inches='tight')
        plt.show()
        
        return filename
    
    