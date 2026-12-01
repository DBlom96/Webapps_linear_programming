from core.models import SimplexStep, LPProblem, Constraint
from visualization.formatting import FRACTION_FORMAT, SCIENTIFIC_FORMAT
from visualization.math_notation import latex_number, latex_variable, latex_problem, latex_pivot_operations


def test_numbers():
    assert latex_number(-2/3, FRACTION_FORMAT) == r'-\frac{2}{3}'
    assert latex_number(1.2e-6, SCIENTIFIC_FORMAT) == r'1.2000\times 10^{-6}'
    assert latex_number(1e-8) != '0'


def test_variables():
    assert latex_variable('x12') == 'x_{12}'
    assert latex_variable('a_1') == r'\text{a\_1}'


def test_problem():
    problem = LPProblem(objective=(3, -1), constraints=(Constraint((1, 2), '<=', 4),))
    text = latex_problem(problem)
    assert r'\max' in text and r'\leq' in text and r'\geq' in text


def test_pivot():
    step = SimplexStep(iteration=0, tableau=((2., 1., 4.), (-3., 0., 0.)), column_names=('x1','s1'), basis=(1,), solution=(0.,), objective_value=0., pivot_row=0, pivot_column=0, pivot_value=2.)
    assert latex_pivot_operations(step) == (r'R_{1}\leftarrow\frac{R_{1}}{2}', r'R_Q\leftarrow R_Q+3\,R_{1}')
    from dataclasses import replace
    assert latex_pivot_operations(replace(step, pivot_row=None, pivot_column=None)) == ()


def test_problem_subject_to():
    problem = LPProblem(objective=(1, 2), constraints=(Constraint((1, 0), '>=', 1), Constraint((0, 1), '=', 2)), sense='min')
    text = latex_problem(problem)
    assert text.count(r'\text{subject to}') == 1
    assert r'\min' in text and r'\geq' in text
