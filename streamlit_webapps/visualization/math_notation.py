"""Pure LaTeX presentation helpers; no solver or UI dependencies."""
import re
from math import isfinite
from core.models import LPProblem, SimplexStep
from visualization.formatting import DEFAULT_FORMAT, FormatOptions, format_number


def latex_number(value: float, options: FormatOptions = DEFAULT_FORMAT) -> str:
    text = format_number(value, options)
    if text in ('∞', '-∞', 'NaN'):
        return {'∞': r'\infty', '-∞': r'-\infty', 'NaN': r'\mathrm{NaN}'}[text]
    if '/' in text:
        numerator, denominator = text.split('/')
        sign = '-' if numerator.startswith('-') else ''
        return sign + r'\frac{' + numerator.lstrip('-') + '}{' + denominator + '}'
    if 'e' in text:
        mantissa, exponent = text.split('e')
        return mantissa + r'\times 10^{' + str(int(exponent)) + '}'
    if value != 0 and float(text) == 0:
        mantissa, exponent = f'{value:.{options.decimals}e}'.split('e')
        return mantissa + r'\times 10^{' + str(int(exponent)) + '}'
    return text


def latex_variable(name: str) -> str:
    match = re.fullmatch(r'([A-Za-z]+)([0-9]*)', name)
    if match:
        base, index = match.groups()
        base = base if len(base) == 1 else r'\mathrm{' + base + '}'
        return base + ('_{' + index + '}' if index else '')
    escapes = {'\\': r'\backslash{}', '{': r'\{', '}': r'\}', '_': r'\_', '%': r'\%', '$': r'\$', '&': r'\&', '#': r'\#', '^': r'\^{}', '~': r'\~{}'}
    return r'\text{' + ''.join(escapes.get(c, c) for c in name) + '}'


def latex_expression(coefficients, names, options=DEFAULT_FORMAT):
    if len(coefficients) != len(names):
        raise ValueError('Coefficient and variable counts differ.')
    terms = []
    for coefficient, name in zip(coefficients, names):
        if not isfinite(coefficient):
            raise ValueError('Non-finite coefficient.')
        if coefficient == 0:
            continue
        magnitude = abs(coefficient)
        term = ('' if magnitude == 1 else latex_number(magnitude, options) + r'\,') + latex_variable(name)
        terms.append(('-' if coefficient < 0 else '+' if terms else '') + term)
    return ' '.join(terms) or '0'


def latex_problem(problem: LPProblem, options=DEFAULT_FORMAT) -> str:
    sense = {'max': r'\max', 'min': r'\min'}[problem.sense]
    lines = [sense + r'\quad &Z=' + latex_expression(problem.objective, problem.variables, options)]
    for index, constraint in enumerate(problem.constraints):
        relation = {'<=': r'\leq', '>=': r'\geq', '=': '='}[constraint.sense]
        prefix = r'\text{subject to}\quad &' if index == 0 else '&'
        lines.append(prefix + latex_expression(constraint.coefficients, problem.variables, options) + relation + latex_number(constraint.rhs, options))
    lines.append('&' + ', '.join(map(latex_variable, problem.variables)) + r'\geq 0')
    return r'\begin{aligned}' + r'\\'.join(lines) + r'\end{aligned}'


def latex_pivot_operations(step: SimplexStep, options=DEFAULT_FORMAT) -> tuple[str, ...]:
    """Describe operations on the current snapshot, including the objective row."""
    if not step.has_pivot:
        return ()
    p, c = step.pivot_row, step.pivot_column
    if not (0 <= p < len(step.tableau)-1 and 0 <= c < len(step.tableau[p])-1):
        raise ValueError('Invalid pivot indices.')
    pivot = step.tableau[p][c]
    if not isfinite(pivot) or pivot == 0:
        raise ValueError('Invalid pivot element.')
    row = 'R_{' + str(p+1) + '}'
    operations = [row + r'\leftarrow\frac{' + row + '}{' + latex_number(pivot, options) + '}']
    for i, values in enumerate(step.tableau):
        if i == p or values[c] == 0:
            continue
        target = 'R_Q' if i == len(step.tableau)-1 else 'R_{' + str(i+1) + '}'
        factor = values[c]
        operations.append(target + r'\leftarrow ' + target + ('+' if factor < 0 else '-') + ('' if abs(factor)==1 else latex_number(abs(factor), options) + r'\,') + row)
    return tuple(operations)
