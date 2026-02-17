function generate_comparative_plots(ControllerData, tank_names, allResultsCell, FIT_matrix)
    % Generate comparative plots across controllers with print-friendly styling
    
    nControllers = length(ControllerData);
    nTanks = length(tank_names);
    
    % Define print-friendly line styles and darker colors
    line_styles = {'-', '--', ':', '-.'};
    colors = [0 0 0;           % Black
              0.3 0.3 0.3;     % Dark gray
              0.6 0.6 0.6];    % Medium gray
    
    controller_names = {ControllerData.name};
    
    % 1) FIT Comparison Bar Chart
    figure('Position', [100, 100, 1000, 600], 'Name', 'FIT Comparison');
    h = bar(FIT_matrix');
    
    % Set different patterns for bars
    patterns = {'/', '\', '|'};
    for c = 1:nControllers
        % Apply different hatch patterns for black and white printing
        if verLessThan('matlab', '9.4')
            % For older MATLAB versions, use different shades
            h(c).FaceColor = colors(c,:);
        else
            % For newer versions, use hatch patterns
            h(c).FaceColor = 'white';
            h(c).FaceAlpha = 0.7;
            hatchfill2(h(c), patterns{c}, 'Fill', true);
        end
    end
    
    xlabel('Tanks');
    ylabel('FIT (%)');
    xticklabels(tank_names);
    legend(controller_names, 'Location', 'best');
    title('FIT Comparison Across Controllers for All Tanks');
    grid on;
    set(gcf, 'PaperPositionMode', 'auto'); % Maintain size when printing
    saveas(gcf, 'FIT_comparison.png');
    
    % 2) Performance Metrics Comparison
    metrics_to_plot = {'IAE', 'Overshoot_pct', 'SettlingTime_s', 'ResilienceIndex'};
    metric_titles = {'IAE', 'Overshoot (%)', 'Settling Time (s)', 'Resilience Index'};
    
    figure('Position', [100, 100, 1200, 800], 'Name', 'Performance Metrics Comparison');
    for i = 1:length(metrics_to_plot)
        subplot(2, 2, i);
        hold on;
        
        % Extract data for this metric
        metric_data = zeros(nTanks, nControllers);
        for c = 1:nControllers
            metric_data(:, c) = allResultsCell{c}.(metrics_to_plot{i});
        end
        
        % Create bar plot with different patterns
        h = bar(metric_data);
        
        % Set different patterns for bars
        for c = 1:nControllers
            if verLessThan('matlab', '9.4')
                h(c).FaceColor = colors(c,:);
            else
                h(c).FaceColor = 'white';
                hatchfill2(h(c), patterns{c}, 'Fill', true);
            end
        end
        
        set(gca, 'XTickLabel', tank_names, 'FontSize', 10);
        title(metric_titles{i}, 'FontSize', 12, 'FontWeight', 'bold');
        legend(controller_names, 'Location', 'best');
        grid on;
    end
    set(gcf, 'PaperPositionMode', 'auto');
    saveas(gcf, 'performance_metrics_comparison.png');
    
    % 3) Response Comparison for Each Tank
    for k = 1:nTanks
        figure('Position', [100, 100, 1000, 600], 'Name', sprintf('%s Response Comparison', tank_names{k}));
        hold on;
        
        for c = 1:nControllers
            plot(ControllerData(c).time, ControllerData(c).process_variables{k}, ...
                'LineWidth', 2, 'DisplayName', ControllerData(c).name, ...
                'Color', colors(c,:), 'LineStyle', line_styles{c});
        end
        
        % Plot setpoint (use first controller's setpoint as reference)
        plot(ControllerData(1).time, ControllerData(1).setpoints{k}, ...
            '--', 'LineWidth', 2.5, 'Color', [0 0 0], 'DisplayName', 'Setpoint');
        
        title(sprintf('%s: Response Comparison', tank_names{k}), 'FontSize', 14, 'FontWeight', 'bold');
        xlabel('Time (s)', 'FontSize', 12);
        ylabel('Height', 'FontSize', 12);
        legend('Location', 'best');
        grid on;
        set(gcf, 'PaperPositionMode', 'auto');
        saveas(gcf, sprintf('tank%d_response_comparison.png', k));
    end
    
    % 4) Radar Chart for Overall Performance
    figure('Position', [100, 100, 800, 600], 'Name', 'Overall Performance Radar Chart');
    
    % Normalize metrics for radar chart (lower is better for most metrics)
    metrics_radar = {'IAE', 'Overshoot_pct', 'SettlingTime_s', 'ResilienceIndex'};
    nMetrics = length(metrics_radar);
    
    % Prepare data for radar chart
    radar_data = zeros(nMetrics, nControllers);
    for i = 1:nMetrics
        for c = 1:nControllers
            % Average across tanks for each controller
            values = allResultsCell{c}.(metrics_radar{i});
            radar_data(i, c) = mean(values, 'omitnan');
        end
        
        % Normalize (invert metrics where lower is better)
        if ismember(metrics_radar{i}, {'IAE', 'Overshoot_pct', 'SettlingTime_s'})
            radar_data(i, :) = 1 ./ (radar_data(i, :) + eps);
        end
    end
    
    % Normalize to 0-1 range
    for i = 1:nMetrics
        radar_data(i, :) = (radar_data(i, :) - min(radar_data(i, :))) / ...
                          (max(radar_data(i, :)) - min(radar_data(i, :)) + eps);
    end
    
    % Create radar chart with print-friendly styling
    create_radar_chart(radar_data, metrics_radar, controller_names, colors, line_styles);
    title('Normalized Performance Comparison');
    set(gcf, 'PaperPositionMode', 'auto');
    saveas(gcf, 'performance_radar_chart.png');
end

function create_radar_chart(data, labels, controller_names, colors, line_styles)
    % Simple radar plot implementation with print-friendly styling
    nMetrics = size(data, 1);
    nControllers = size(data, 2);
    
    angles = linspace(0, 2*pi, nMetrics+1);
    angles = angles(1:end-1);
    
    hold on;
    
    % Create the radar plot with different line styles
    for c = 1:nControllers
        % Close the polygon
        plot_data = [data(:, c); data(1, c)];
        plot_angles = [angles, angles(1)];
        
        % Convert to Cartesian coordinates
        x = plot_data .* cos(plot_angles);
        y = plot_data .* sin(plot_angles);
        
        plot(x, y, 'LineWidth', 2.5, 'Color', colors(c, :), ...
            'LineStyle', line_styles{c}, 'Marker', 'o', 'MarkerSize', 4);
    end
    
    % Add axis labels
    for i = 1:nMetrics
        x = 1.1 * cos(angles(i));
        y = 1.1 * sin(angles(i));
        text(x, y, labels{i}, 'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold');
    end
    
    % Set axis properties
    axis equal;
    axis off;
    xlim([-1.2, 1.2]);
    ylim([-1.2, 1.2]);
    
    % Add grid lines
    for r = 0.2:0.2:1
        rectangle('Position', [-r, -r, 2*r, 2*r], 'Curvature', [1, 1], ...
                 'EdgeColor', [0.6, 0.6, 0.6], 'LineStyle', '--', 'LineWidth', 0.5);
    end
    
    % Add radial grid lines
    for i = 1:nMetrics
        x = [0, cos(angles(i))];
        y = [0, sin(angles(i))];
        line(x, y, 'Color', [0.6, 0.6, 0.6], 'LineStyle', '--', 'LineWidth', 0.5);
    end
    
    legend(controller_names, 'Location', 'best', 'TextColor', [0.2 0.2 0.2]);
end