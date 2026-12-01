from examples.lp_problems import get_problem

from visualization.lp_plot import create_lp_figure

from visualization.styles import get_plot_config


problem = get_problem("basic_max")

fig = create_lp_figure(problem)

fig.show(
    config=get_plot_config(),
)