import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Tuple, Dict, Any, Sequence
from src.preprocessing.constant import FitBitColumns, Predictor


def set_plot_theme(style: str = "whitegrid", palette: str = "colorblind", context: str = "notebook") -> Dict[str, Any]:
    """
    Set universal plotting theme and return default style parameters.

    Parameters
    ----------
    style : str, default="whitegrid"
        Seaborn style ('whitegrid', 'darkgrid', 'white', 'dark', 'ticks').
    palette : str, default="colorblind"
        Seaborn color palette.
    context : str, default="notebook"
        Seaborn context ('paper', 'notebook', 'talk', 'poster').

    Returns
    -------
    Dict[str, Any]
        Dictionary of default plotting parameters that can be overridden.
    """
    sns.set_style(style)
    sns.set_palette(palette)
    sns.set_context(context)

    # Default theme parameters
    theme_params = {
        'figure.figsize': (10, 6),
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
    }

    plt.rcParams.update(theme_params)

    return {
        'alpha': 0.5,
        'scatter_size': 50,
        'scatter_color': 'steelblue',
        'regression_color': 'darkred',
        'regression_linewidth': 2,
        'grid_alpha': 0.3,
        'stats_box_alpha': 0.5,
    }


def _build_age_groups(
    data: pd.DataFrame,
    age_col: str,
    n_age_groups: int,
    age_bins: Optional[Sequence[float]] = None,
    age_labels: Optional[Sequence[str]] = None,
) -> tuple[pd.Series, list[str], Optional[list[float]]]:
    """
    Build categorical age groups from either explicit bins or quantile binning.
    """
    if age_bins is not None:
        if age_labels is None:
            raise ValueError("age_labels must be provided when age_bins is set")
        if len(age_bins) < 2:
            raise ValueError("age_bins must contain at least two edges")
        if len(age_labels) != len(age_bins) - 1:
            raise ValueError("age_labels length must match len(age_bins) - 1")
        if any(right <= left for left, right in zip(age_bins, age_bins[1:])):
            raise ValueError("age_bins must be strictly increasing")

        groups = pd.cut(
            data[age_col],
            bins=list(age_bins),
            labels=list(age_labels),
            right=False,
            include_lowest=True,
        )
        return groups, list(age_labels), None

    group_labels = [f'Age {i+1}' for i in range(n_age_groups)]
    groups, quantile_bins = pd.qcut(
        data[age_col],
        q=n_age_groups,
        labels=group_labels,
        retbins=True,
        duplicates='drop',
    )
    actual_labels = list(groups.cat.categories)
    return groups, actual_labels, list(quantile_bins)


def _resolve_palette(
    palette: Optional[Any],
    n_colors: int,
) -> list:
    """Resolve a matplotlib/seaborn-compatible palette into an explicit color list."""
    if palette is None:
        return sns.color_palette("husl", n_colors)
    if isinstance(palette, str):
        return sns.color_palette(palette, n_colors)

    colors = list(palette)
    if len(colors) < n_colors:
        raise ValueError("palette must provide at least as many colors as age groups")
    return colors[:n_colors]


def _build_week_ticks(
    week_start_day: int,
    tick_interval_hours: int,
) -> tuple[list[int], list[str]]:
    """Build week-axis tick positions and labels for a Monday/Sunday-first display."""
    if not 1 <= week_start_day <= 7:
        raise ValueError("week_start_day must be in [1, 7]")
    if tick_interval_hours <= 0 or 24 % tick_interval_hours != 0:
        raise ValueError("tick_interval_hours must be a positive divisor of 24")

    weekday_names = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
    ordered_days = [((week_start_day - 1 + offset) % 7) + 1 for offset in range(7)]

    ticks: list[int] = []
    labels: list[str] = []
    for day_offset, day_code in enumerate(ordered_days):
        day_name = weekday_names[day_code - 1]
        for hour in range(0, 24, tick_interval_hours):
            ticks.append(day_offset * 24 + hour)
            labels.append(f"{day_name} {hour:02d}:00")
    return ticks, labels


def plot_intensity_vs_age(
    data: pd.DataFrame,
    intensity_col: str = FitBitColumns.INTENSITY_MEAN,
    age_col: str = Predictor.AGE,
    id_col: str = FitBitColumns.ID,
    sample_pct: float = 1.0,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = "Mean Intensity vs Age",
    xlabel: str = "Mean Intensity",
    ylabel: str = "Age (years)",
    alpha: Optional[float] = None,
    color: Optional[str] = None,
    s: Optional[int] = None,
    ax: Optional[plt.Axes] = None,
    show_regression: bool = True,
    random_state: Optional[int] = 42,
    theme_params: Optional[Dict[str, Any]] = None,
    **kwargs
) -> plt.Axes:
    """
    Visualize mean intensity vs age with each dot representing a participant's overall mean intensity.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing downsampled Fitbit data merged with demographic data.
        Should contain columns for participant ID, intensity, and age.
    intensity_col : str, default=FitBitColumns.INTENSITY_MEAN
        Column name for intensity values.
    age_col : str, default=Predictor.AGE
        Column name for age values.
    id_col : str, default=FitBitColumns.ID
        Column name for participant ID.
    sample_pct : float, default=1.0
        Percentage of participants to randomly sample for plotting (0.0-1.0).
        Use values < 1.0 for large datasets to improve visualization performance.
    figsize : Optional[Tuple[int, int]], default=None
        Figure size if creating a new figure. Uses theme default if None.
    title : str, default="Mean Intensity vs Age"
        Plot title.
    xlabel : str, default="Mean Intensity"
        X-axis label.
    ylabel : str, default="Age (years)"
        Y-axis label.
    alpha : Optional[float], default=None
        Transparency of scatter points (0-1). Uses theme default if None.
    color : Optional[str], default=None
        Color of scatter points. Uses theme default if None.
    s : Optional[int], default=None
        Size of scatter points. Uses theme default if None.
    ax : Optional[plt.Axes], default=None
        Matplotlib axes object. If None, creates a new figure.
    show_regression : bool, default=True
        Whether to show a regression line with confidence interval.
    random_state : Optional[int], default=42
        Random seed for reproducible sampling. Set to None for random sampling.
    theme_params : Optional[Dict[str, Any]], default=None
        Theme parameters from set_plot_theme(). If None, uses current defaults.
    **kwargs
        Additional keyword arguments passed to plt.scatter().

    Returns
    -------
    plt.Axes
        The matplotlib axes object containing the plot.

    Examples
    --------
    >>> # Set theme once for all plots
    >>> theme = set_plot_theme(style='whitegrid', context='talk')
    >>>
    >>> # Basic usage with theme
    >>> ax = plot_intensity_vs_age(fitbit_merged, theme_params=theme)
    >>> plt.show()
    >>>
    >>> # Sample 50% of participants for large datasets
    >>> ax = plot_intensity_vs_age(fitbit_merged, sample_pct=0.5)
    >>> plt.show()
    >>>
    >>> # Override theme parameters
    >>> ax = plot_intensity_vs_age(
    ...     fitbit_merged,
    ...     color='coral',
    ...     alpha=0.3,
    ...     s=30,
    ...     show_regression=False
    ... )
    >>> plt.show()
    """
    # Use theme defaults if not specified
    if theme_params is None:
        theme_params = set_plot_theme()

    alpha = alpha if alpha is not None else theme_params.get('alpha', 0.5)
    color = color if color is not None else theme_params.get('scatter_color', 'steelblue')
    s = s if s is not None else theme_params.get('scatter_size', 50)
    figsize = figsize if figsize is not None else plt.rcParams.get('figure.figsize', (10, 6))

    # Calculate mean intensity per participant
    participant_stats = data.groupby(id_col).agg({
        intensity_col: 'mean',
        age_col: 'first'  # Age should be the same for all records of a participant
    }).reset_index()

    # Sample participants if requested
    total_participants = len(participant_stats)
    if 0 < sample_pct < 1.0:
        sample_size = int(total_participants * sample_pct)
        participant_stats = participant_stats.sample(n=sample_size, random_state=random_state)

    # Create figure if ax not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Create scatter plot
    ax.scatter(
        participant_stats[intensity_col],
        participant_stats[age_col],
        alpha=alpha,
        color=color,
        s=s,
        **kwargs
    )

    # Add regression line if requested
    if show_regression:
        sns.regplot(
            x=intensity_col,
            y=age_col,
            data=participant_stats,
            scatter=False,
            ax=ax,
            color=theme_params.get('regression_color', 'darkred'),
            line_kws={
                'linewidth': theme_params.get('regression_linewidth', 2),
                'label': 'Regression line'
            }
        )
        ax.legend()

    # Set labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold')

    # Add grid for better readability
    ax.grid(True, alpha=theme_params.get('grid_alpha', 0.3), linestyle='--')

    # Add summary statistics as text
    n_sampled = len(participant_stats)
    mean_intensity = participant_stats[intensity_col].mean()
    mean_age = participant_stats[age_col].mean()

    if n_sampled < total_participants:
        stats_text = f'N = {n_sampled} / {total_participants} ({sample_pct*100:.0f}%)\nMean intensity = {mean_intensity:.2f}\nMean age = {mean_age:.1f}'
    else:
        stats_text = f'N = {n_sampled}\nMean intensity = {mean_intensity:.2f}\nMean age = {mean_age:.1f}'

    ax.text(
        0.02, 0.98, stats_text,
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=theme_params.get('stats_box_alpha', 0.5)),
        fontsize=10
    )

    plt.tight_layout()

    return ax


def plot_intensity_vs_weekday(
    data: pd.DataFrame,
    intensity_col: str = FitBitColumns.INTENSITY_MEAN,
    day_col: str = FitBitColumns.DAY,
    age_col: str = Predictor.AGE,
    id_col: str = FitBitColumns.ID,
    n_age_groups: int = 4,
    age_bins: Optional[Sequence[float]] = None,
    age_labels: Optional[Sequence[str]] = None,
    ids: Optional[list] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: str = "Daily Mean Intensity by Weekday and Age Group",
    xlabel: str = "Weekday",
    ylabel: str = "Mean Intensity",
    ax: Optional[plt.Axes] = None,
    theme_params: Optional[Dict[str, Any]] = None,
    show_std: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Visualize daily mean intensity vs weekday, stratified by age groups.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing downsampled Fitbit data merged with demographic data.
        Should contain columns for participant ID, intensity, day, and age.
    intensity_col : str, default=FitBitColumns.INTENSITY_MEAN
        Column name for intensity values.
    day_col : str, default=FitBitColumns.DAY
        Column name for day values (1-7, where 1=Monday).
    age_col : str, default=Predictor.AGE
        Column name for age values.
    id_col : str, default=FitBitColumns.ID
        Column name for participant ID.
    n_age_groups : int, default=4
        Number of age groups to stratify by when explicit bins are not provided.
    age_bins : Optional[Sequence[float]], default=None
        Explicit left-closed, right-open age bin edges. When provided, overrides
        quantile-based grouping.
    age_labels : Optional[Sequence[str]], default=None
        Labels paired with ``age_bins``.
    ids : Optional[list], default=None
        Optional list of specific participant IDs to include. If None, uses all participants.
    figsize : Optional[Tuple[int, int]], default=None
        Figure size if creating a new figure. Uses theme default if None.
    title : str, default="Daily Mean Intensity by Weekday and Age Group"
        Plot title.
    xlabel : str, default="Weekday"
        X-axis label.
    ylabel : str, default="Mean Intensity"
        Y-axis label.
    ax : Optional[plt.Axes], default=None
        Matplotlib axes object. If None, creates a new figure.
    theme_params : Optional[Dict[str, Any]], default=None
        Theme parameters from set_plot_theme(). If None, uses current defaults.
    **kwargs
        Additional keyword arguments passed to plt.plot().

    Returns
    -------
    plt.Axes
        The matplotlib axes object containing the plot.

    Examples
    --------
    >>> # Basic usage with 4 age groups
    >>> theme = set_plot_theme()
    >>> ax = plot_intensity_vs_weekday(fitbit_merged, theme_params=theme)
    >>> plt.show()
    >>>
    >>> # Use 3 age groups
    >>> ax = plot_intensity_vs_weekday(fitbit_merged, n_age_groups=3)
    >>> plt.show()
    >>>
    >>> # Filter to specific participants
    >>> specific_ids = [21005.0, 21006.0, 21007.0]
    >>> ax = plot_intensity_vs_weekday(fitbit_merged, ids=specific_ids)
    >>> plt.show()
    """
    # Use theme defaults if not specified
    if theme_params is None:
        theme_params = set_plot_theme()

    figsize = figsize if figsize is not None else plt.rcParams.get('figure.figsize', (10, 6))

    # Filter to specific IDs if provided
    if ids is not None:
        data = data[data[id_col].isin(ids)]

    # Calculate daily mean intensity: first aggregate all 5-min intervals within each day
    daily_stats = data.groupby([id_col, day_col]).agg({
        intensity_col: 'mean',
        age_col: 'first'  # Age is constant per participant
    }).reset_index()

    # Create age groups using explicit bins if provided, otherwise quantile binning
    daily_stats['age_group'], group_labels, computed_age_bins = _build_age_groups(
        daily_stats,
        age_col=age_col,
        n_age_groups=n_age_groups,
        age_bins=age_bins,
        age_labels=age_labels,
    )

    # Map day numbers to weekday names
    weekday_names = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
    daily_stats['weekday'] = daily_stats[day_col].apply(
        lambda x: weekday_names[int(x) - 1] if 1 <= x <= 7 else 'Unknown'
    )

    # Calculate mean intensity for each weekday and age group
    weekday_age_summary = daily_stats.groupby(
        ['weekday', 'age_group'],
        observed=False,
    )[intensity_col].agg(['mean', 'std', 'count']).reset_index()

    # Create figure if ax not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Get color palette
    colors = sns.color_palette("husl", len(group_labels))

    # Plot line for each age group
    for i, age_group in enumerate(group_labels):
        group_data = weekday_age_summary[weekday_age_summary['age_group'] == age_group]
        group_data['weekday'] = pd.Categorical(
            group_data['weekday'],
            categories=weekday_names,
            ordered=True
        )
        group_data = group_data.sort_values('weekday')

        if computed_age_bins is None:
            label = str(age_group)
        else:
            age_idx = group_labels.index(age_group)
            age_min = computed_age_bins[age_idx]
            age_max = computed_age_bins[age_idx + 1]
            label = f'{age_group}: {age_min:.0f}-{age_max:.0f} years'

        ax.plot(
            group_data['weekday'],
            group_data['mean'],
            marker='o',
            linewidth=2,
            markersize=8,
            color=colors[i],
            label=label,
            **kwargs
        )

        # Add error bars (±1 std)
        if show_std:
            ax.fill_between(
                range(len(group_data)),
                group_data['mean'] - group_data['std'],
                group_data['mean'] + group_data['std'],
                color=colors[i],
                alpha=0.2
            )

    # Set labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold')

    # Add legend
    ax.legend(loc='best', framealpha=0.9)

    # Add grid for better readability
    ax.grid(True, alpha=theme_params.get('grid_alpha', 0.3), linestyle='--')

    # Add summary statistics as text
    n_participants = daily_stats[id_col].nunique()
    n_observations = len(daily_stats)
    mean_intensity = daily_stats[intensity_col].mean()

    stats_text = f'N = {n_participants} participants\nObservations = {n_observations}\nOverall mean = {mean_intensity:.2f}'
    ax.text(
        0.02, 0.98, stats_text,
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=theme_params.get('stats_box_alpha', 0.5)),
        fontsize=10
    )

    plt.tight_layout()

    return ax


def plot_histogram(
    data: pd.DataFrame,
    col: str,
    bins: int = 30,
    figsize: Optional[Tuple[int, int]] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    color: Optional[str] = None,
    edgecolor: str = 'black',
    alpha: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
    show_stats: bool = True,
    kde: bool = False,
    theme_params: Optional[Dict[str, Any]] = None,
    **kwargs
) -> plt.Axes:
    """
    Create a histogram for a specified column.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the data to plot.
    col : str
        Column name to create histogram for.
    bins : int, default=30
        Number of bins for the histogram.
    figsize : Optional[Tuple[int, int]], default=None
        Figure size if creating a new figure. Uses theme default if None.
    title : Optional[str], default=None
        Plot title. If None, uses "Distribution of {col}".
    xlabel : Optional[str], default=None
        X-axis label. If None, uses the column name.
    ylabel : Optional[str], default=None
        Y-axis label. If None, uses "Frequency".
    color : Optional[str], default=None
        Color for histogram bars. Uses theme default if None.
    edgecolor : str, default='black'
        Color for bar edges.
    alpha : Optional[float], default=None
        Transparency of bars (0-1). Uses theme default if None.
    ax : Optional[plt.Axes], default=None
        Matplotlib axes object. If None, creates a new figure.
    show_stats : bool, default=True
        Whether to display summary statistics on the plot.
    kde : bool, default=False
        Whether to overlay a kernel density estimate curve.
    theme_params : Optional[Dict[str, Any]], default=None
        Theme parameters from set_plot_theme(). If None, uses current defaults.
    **kwargs
        Additional keyword arguments passed to plt.hist() or sns.histplot().

    Returns
    -------
    plt.Axes
        The matplotlib axes object containing the plot.

    Examples
    --------
    >>> # Basic histogram
    >>> theme = set_plot_theme()
    >>> ax = plot_histogram(fitbit_merged, col='intensity_mean', theme_params=theme)
    >>> plt.show()
    >>>
    >>> # Histogram with KDE and custom labels
    >>> ax = plot_histogram(
    ...     fitbit_merged,
    ...     col='RIDAGEYR',
    ...     bins=50,
    ...     xlabel='Age (years)',
    ...     ylabel='Count',
    ...     title='Age Distribution',
    ...     kde=True
    ... )
    >>> plt.show()
    >>>
    >>> # Custom colors
    >>> ax = plot_histogram(
    ...     fitbit_merged,
    ...     col='intensity_mean',
    ...     color='coral',
    ...     alpha=0.7
    ... )
    >>> plt.show()
    """
    # Use theme defaults if not specified
    if theme_params is None:
        theme_params = set_plot_theme()

    alpha = alpha if alpha is not None else theme_params.get('alpha', 0.7)
    color = color if color is not None else theme_params.get('scatter_color', 'steelblue')
    figsize = figsize if figsize is not None else plt.rcParams.get('figure.figsize', (10, 6))

    # Set default labels if not provided
    title = title if title is not None else f'Distribution of {col}'
    xlabel = xlabel if xlabel is not None else col
    ylabel = ylabel if ylabel is not None else 'Frequency'

    # Create figure if ax not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Remove NaN values
    plot_data = data[col].dropna()

    # Create histogram
    if kde:
        # Use seaborn for histogram with KDE
        sns.histplot(
            data=plot_data,
            bins=bins,
            color=color,
            edgecolor=edgecolor,
            alpha=alpha,
            kde=True,
            ax=ax,
            **kwargs
        )
    else:
        # Use matplotlib for simple histogram
        ax.hist(
            plot_data,
            bins=bins,
            color=color,
            edgecolor=edgecolor,
            alpha=alpha,
            **kwargs
        )

    # Set labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold')

    # Add grid for better readability
    ax.grid(True, alpha=theme_params.get('grid_alpha', 0.3), linestyle='--', axis='y')

    # Add summary statistics as text
    if show_stats:
        mean_val = plot_data.mean()
        median_val = plot_data.median()
        std_val = plot_data.std()
        n_val = len(plot_data)

        stats_text = f'N = {n_val}\nMean = {mean_val:.2f}\nMedian = {median_val:.2f}\nStd = {std_val:.2f}'
        ax.text(
            0.98, 0.98, stats_text,
            transform=ax.transAxes,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=theme_params.get('stats_box_alpha', 0.5)),
            fontsize=10
        )

    plt.tight_layout()

    return ax


def plot_intensity_timeseries_by_hour(
    data: pd.DataFrame,
    intensity_col: str = FitBitColumns.INTENSITY_MEAN,
    hour_col: str = FitBitColumns.HOUR,
    day_col: str = FitBitColumns.DAY,
    age_col: str = Predictor.AGE,
    id_col: str = FitBitColumns.ID,
    n_age_groups: int = 4,
    age_bins: Optional[Sequence[float]] = None,
    age_labels: Optional[Sequence[str]] = None,
    ids: Optional[list] = None,
    figsize: Optional[Tuple[int, int]] = None,
    title: Optional[str] = "Mean Intensity Time Series by Hour and Age Group",
    xlabel: str = "Time of Week",
    ylabel: str = "Mean Intensity",
    ax: Optional[plt.Axes] = None,
    show_std: bool = True,
    show_stats: bool = True,
    legend_title: Optional[str] = None,
    legend_ncol: int = 1,
    legend_loc: str = 'best',
    legend_bbox_to_anchor: Optional[Tuple[float, float]] = None,
    legend_frameon: bool = True,
    axis_label_fontsize: Optional[float] = None,
    tick_label_fontsize: Optional[float] = None,
    legend_fontsize: Optional[float] = None,
    legend_title_fontsize: Optional[float] = None,
    line_width: float = 2.0,
    y_headroom: float = 0.0,
    week_start_day: int = 1,
    tick_interval_hours: int = 24,
    palette: Optional[Any] = None,
    theme_params: Optional[Dict[str, Any]] = None,
    **kwargs
) -> plt.Axes:
    """
    Visualize mean intensity time series by hour over one week, stratified by age groups.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing downsampled Fitbit data merged with demographic data.
        Should contain columns for participant ID, intensity, hour, day, and age.
    intensity_col : str, default=FitBitColumns.INTENSITY_MEAN
        Column name for intensity values.
    hour_col : str, default=FitBitColumns.HOUR
        Column name for hour values (0-23).
    day_col : str, default=FitBitColumns.DAY
        Column name for day values (1-7 for week).
    age_col : str, default=Predictor.AGE
        Column name for age values.
    id_col : str, default=FitBitColumns.ID
        Column name for participant ID.
    n_age_groups : int, default=4
        Number of age groups to stratify by (uses quantile-based binning).
    ids : Optional[list], default=None
        Optional list of specific participant IDs to include. If None, uses all participants.
    figsize : Optional[Tuple[int, int]], default=None
        Figure size if creating a new figure. Uses theme default if None.
    title : Optional[str], default="Mean Intensity Time Series by Hour and Age Group"
        Plot title. Set to ``None`` to omit the title entirely.
    xlabel : str, default="Time of Week"
        X-axis label.
    ylabel : str, default="Mean Intensity"
        Y-axis label.
    ax : Optional[plt.Axes], default=None
        Matplotlib axes object. If None, creates a new figure.
    show_std : bool, default=True
        Whether to show standard deviation as shaded area.
    show_stats : bool, default=True
        Whether to show the participant and observation summary text box.
    legend_title : Optional[str], default=None
        Optional title for the legend.
    legend_ncol : int, default=1
        Number of legend columns.
    legend_loc : str, default='best'
        Legend location passed to Matplotlib.
    legend_bbox_to_anchor : Optional[Tuple[float, float]], default=None
        Optional anchor for placing the legend outside the axes.
    legend_frameon : bool, default=True
        Whether to draw a legend frame box.
    axis_label_fontsize : Optional[float], default=None
        Optional font size for x/y axis labels.
    tick_label_fontsize : Optional[float], default=None
        Optional font size for x/y tick labels.
    legend_fontsize : Optional[float], default=None
        Optional font size for legend entries.
    legend_title_fontsize : Optional[float], default=None
        Optional font size for the legend title.
    line_width : float, default=2.0
        Width of each age-group line.
    y_headroom : float, default=0.0
        Extra vertical space to add above the plotted data as a fraction of the
        current y-axis span.
    week_start_day : int, default=1
        Day to place at x=0 using NHANES weekday coding (1=Sunday, 2=Monday, ...).
    tick_interval_hours : int, default=24
        Spacing between x-axis tick marks. Must evenly divide 24.
    palette : Optional[Any], default=None
        Seaborn palette name or explicit list of colors for the age-group lines.
    theme_params : Optional[Dict[str, Any]], default=None
        Theme parameters from set_plot_theme(). If None, uses current defaults.
    **kwargs
        Additional keyword arguments passed to plt.plot().

    Returns
    -------
    plt.Axes
        The matplotlib axes object containing the plot.

    Examples
    --------
    >>> # Basic hourly time series with age groups
    >>> theme = set_plot_theme()
    >>> ax = plot_intensity_timeseries_by_hour(fitbit_merged, theme_params=theme)
    >>> plt.show()
    >>>
    >>> # Use 3 age groups without std bands
    >>> ax = plot_intensity_timeseries_by_hour(
    ...     fitbit_merged,
    ...     n_age_groups=3,
    ...     show_std=False
    ... )
    >>> plt.show()
    >>>
    >>> # Filter to specific participants
    >>> specific_ids = [21005.0, 21006.0, 21007.0]
    >>> ax = plot_intensity_timeseries_by_hour(fitbit_merged, ids=specific_ids)
    >>> plt.show()
    """
    # Use theme defaults if not specified
    if theme_params is None:
        theme_params = set_plot_theme()

    figsize = figsize if figsize is not None else plt.rcParams.get('figure.figsize', (14, 6))

    # Filter to specific IDs if provided
    if ids is not None:
        data = data[data[id_col].isin(ids)]

    if not 1 <= week_start_day <= 7:
        raise ValueError("week_start_day must be in [1, 7]")
    if y_headroom < 0:
        raise ValueError("y_headroom must be non-negative")
    if line_width <= 0:
        raise ValueError("line_width must be positive")

    # Create hour index and optionally rotate the week so a given day starts first.
    data = data.copy()
    data['hour_index'] = ((data[day_col] - week_start_day) % 7) * 24 + data[hour_col]

    # Calculate mean intensity per participant per hour index
    hourly_stats = data.groupby([id_col, 'hour_index']).agg({
        intensity_col: 'mean',
        age_col: 'first'  # Age is constant per participant
    }).reset_index()

    # Create age groups using explicit bins if provided, otherwise quantile binning
    hourly_stats['age_group'], group_labels, computed_age_bins = _build_age_groups(
        hourly_stats,
        age_col=age_col,
        n_age_groups=n_age_groups,
        age_bins=age_bins,
        age_labels=age_labels,
    )

    # Calculate mean intensity for each hour index and age group
    hourly_age_summary = hourly_stats.groupby(
        ['hour_index', 'age_group'],
        observed=False,
    )[intensity_col].agg(['mean', 'std', 'count']).reset_index()

    # Create figure if ax not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Get color palette
    colors = _resolve_palette(palette, len(group_labels))

    # Plot line for each age group
    for i, age_group in enumerate(group_labels):
        group_data = hourly_age_summary[hourly_age_summary['age_group'] == age_group].sort_values('hour_index')

        if computed_age_bins is None:
            label = str(age_group)
        else:
            age_idx = group_labels.index(age_group)
            age_min = computed_age_bins[age_idx]
            age_max = computed_age_bins[age_idx + 1]
            label = f'{age_group}: {age_min:.0f}-{age_max:.0f} years'

        # Plot main line
        ax.plot(
            group_data['hour_index'],
            group_data['mean'],
            linewidth=line_width,
            color=colors[i],
            label=label,
            **kwargs
        )

        # Add standard deviation as shaded area
        if show_std:
            ax.fill_between(
                group_data['hour_index'],
                group_data['mean'] - group_data['std'],
                group_data['mean'] + group_data['std'],
                color=colors[i],
                alpha=0.2
            )

    # Set labels and title
    ax.set_xlabel(xlabel, fontsize=axis_label_fontsize)
    ax.set_ylabel(ylabel, fontsize=axis_label_fontsize)
    if title is not None:
        ax.set_title(title, fontweight='bold')
    else:
        ax.set_title("")

    # Add vertical lines to separate days
    for day in range(1, 7):
        ax.axvline(x=day * 24, color='gray', linestyle='--', alpha=0.25, linewidth=0.8)

    # Set x-axis ticks to show day and time labels
    ax.set_xlim(0, 7 * 24)
    tick_positions, tick_labels = _build_week_ticks(
        week_start_day=week_start_day,
        tick_interval_hours=tick_interval_hours,
    )
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(
        tick_labels,
        rotation=45 if tick_interval_hours < 24 else 0,
        ha='right' if tick_interval_hours < 24 else 'center',
    )
    if tick_label_fontsize is not None:
        ax.tick_params(axis='both', labelsize=tick_label_fontsize)

    if y_headroom:
        y_min, y_max = ax.get_ylim()
        y_span = y_max - y_min
        ax.set_ylim(y_min, y_max + y_span * y_headroom)

    # Add legend
    ax.legend(
        loc=legend_loc,
        bbox_to_anchor=legend_bbox_to_anchor,
        ncol=legend_ncol,
        frameon=legend_frameon,
        framealpha=0.9 if legend_frameon else None,
        title=legend_title,
        fontsize=legend_fontsize,
        title_fontsize=legend_title_fontsize,
    )

    # Add grid for better readability
    ax.grid(True, alpha=theme_params.get('grid_alpha', 0.3), linestyle='--', axis='y')

    # Add summary statistics as text
    if show_stats:
        n_participants = hourly_stats[id_col].nunique()
        n_observations = len(hourly_stats)
        mean_intensity = hourly_stats[intensity_col].mean()

        stats_text = f'N = {n_participants} participants\nObservations = {n_observations}\nOverall mean = {mean_intensity:.2f}'
        ax.text(
            0.02, 0.98, stats_text,
            transform=ax.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=theme_params.get('stats_box_alpha', 0.5)),
            fontsize=10
        )

    plt.tight_layout()

    return ax
