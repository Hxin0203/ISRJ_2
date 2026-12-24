function render_peak_errors(root, dest)
% Rebuild the range-error survival curves in Fig. S6 from measured counts.
if nargin < 1
    root = fileparts(fileparts(mfilename('fullpath')));
end
if nargin < 2
    dest = fullfile(root, 'figures');
end
if ~exist(dest, 'dir')
    mkdir(dest);
end
data = readtable(fullfile(root, 'data', 'review', 'peak_tail.csv'));
cases = [-22 20; -22 35; -26 35; -30 20];
colors = [0.10 0.29 0.55; 0.80 0.33 0.06; 0.00 0.47 0.40];
width = 7.05;
height = 5.05;
f = figure('Visible', 'off', 'Color', 'w', 'Renderer', 'painters', ...
    'Units', 'inches', 'Position', [0.1 0.1 width height], ...
    'PaperUnits', 'inches', 'PaperSize', [width height], ...
    'PaperPosition', [0 0 width height], 'InvertHardcopy', 'off');
cleanup = onCleanup(@() close(f));
for panel = 1:4
    snr = cases(panel, 1);
    jsr = cases(panel, 2);
    group = data(data.snr_db == snr & data.jsr_db == jsr, :);
    x = group.tolerance_bins;
    tails = [group.clean_pct group.indep_pct group.same_pct];
    assert(isequal(x, (0:1128)') && all(all(diff(tails) <= 0)));
    left = 0.106 + 0.478 * mod(panel-1, 2);
    bottom = 0.632 - 0.497 * floor((panel-1) / 2);
    ax = axes(f, 'Position', [left bottom 0.389 0.338], 'YScale', 'log');
    hold(ax, 'on');
    grid(ax, 'on');
    box(ax, 'on');
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 8.5, 'LineWidth', 0.65, ...
        'TickDir', 'in', 'YMinorGrid', 'off', 'GridColor', [0.86 0.87 0.89], ...
        'GridAlpha', 1, 'TickLength', [0.014 0.014], 'XLim', [0 1128], ...
        'XTick', 0:200:1000, 'YLim', [0.03 120], 'YTick', [0.1 1 10 100], ...
        'YTickLabel', {'0.1','1','10','100'});
    styles = {'-', '--', '-'};
    lines = gobjects(1, 3);
    for j = 1:3
        positive = tails(:, j) > 0;
        lines(j) = stairs(ax, x(positive), tails(positive, j), styles{j}, ...
            'Color', colors(j, :), 'LineWidth', 1.08);
    end
    xlabel(ax, 'Range tolerance (bins)');
    if mod(panel, 2) == 1
        ylabel(ax, 'Exceedance probability (%)');
    end
    if panel == 1
        lg = legend(ax, lines, {'Clean','Independent','Same noise'}, ...
            'Location', 'northeast', 'FontSize', 7.6, 'EdgeColor', [0.15 0.15 0.15]);
        lg.ItemTokenSize = [15 8];
    end
    label = sprintf('(%c)   SNR = %d dB,  JSR = %d dB', 96+panel, snr, jsr);
    annotation(f, 'textbox', [left bottom-0.134 0.389 0.051], 'String', label, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontName', 'Times New Roman', 'FontSize', 9.2, 'EdgeColor', 'none', 'Margin', 0);
end
drawnow;
print(f, fullfile(dest, 'S6.pdf'), '-dpdf', '-painters');
print(f, fullfile(dest, 'S6.png'), '-dpng', '-r600');
end
