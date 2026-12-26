mod box_whisker;
mod histogram;
mod line_graph;
mod radial_line_graph;
mod scattergram;

pub mod html;

pub use box_whisker::BoxAndWhiskerPlot;
pub use histogram::Histogram;
pub use line_graph::LineGraph;
pub use radial_line_graph::RadialLineGraph;
pub use scattergram::Scattergram;

/// Quotes `text` as a JavaScript string literal for use inside a `<script>` block.
fn js_string(text: &str) -> String {
    // A `</script>` inside the string would otherwise end the script block.
    serde_json::Value::from(text).to_string().replace('<', "\\u003c")
}

fn js_string_array(items: &[String]) -> String {
    let quoted: Vec<String> = items.iter().map(|item| js_string(item)).collect();
    format!("[{}]", quoted.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LABEL: &str = "say \"hi\" \\ </script>";
    const QUOTED: &str = r#""say \"hi\" \\ \u003c/script>""#;

    fn histogram(label: &str) -> String {
        Histogram {
            parent_id: "histo".to_string(),
            width: 700.0,
            height: 500.0,
            freq_data: vec![1, 2, 3],
            min_bin_val: 0.0,
            bin_width: 1.0,
            x_axis_label: label.to_string(),
            cumulative: false,
        }
        .get_svg()
    }

    fn scattergram(label: &str) -> String {
        Scattergram {
            parent_id: "graph".to_string(),
            width: 700.0,
            height: 500.0,
            data_x: vec![vec![1.0, 2.0]],
            data_y: vec![vec![3.0, 4.0]],
            series_labels: vec![label.to_string()],
            x_axis_label: label.to_string(),
            y_axis_label: label.to_string(),
            draw_trendline: false,
            draw_gridlines: true,
            draw_legend: false,
            draw_grey_background: false,
        }
        .get_svg()
    }

    #[test]
    fn report_scripts_have_no_escaped_quotes() {
        // `\"` outside a string is a syntax error that stops the whole chart.
        for script in [histogram("Value"), scattergram("Value")] {
            assert!(!script.contains("\\\""));
        }
    }

    #[test]
    fn report_labels_are_quoted_for_javascript() {
        let histo = histogram(LABEL);
        assert!(histo.contains(&format!("var xAxisLabel = {QUOTED};")));

        let scatter = scattergram(LABEL);
        assert!(scatter.contains(&format!("seriesLabels: [{QUOTED}],")));
        assert!(scatter.contains(&format!("xAxisLabel: {QUOTED},")));
        assert!(scatter.contains(&format!("yAxisLabel: {QUOTED},")));

        for script in [histo, scatter] {
            assert_eq!(script.matches("</script>").count(), 1);
        }
    }

    #[test]
    fn report_labels_are_shown_as_text() {
        // `innerHTML` would turn markup in a field name into live HTML.
        let histo = histogram("Value");
        assert!(histo.contains("xAxislabel.textContent = xAxisLabel;"));

        let scatter = scattergram("Value");
        for label in ["xAxisLabel", "yAxisLabel", "seriesLabels[s]"] {
            assert!(scatter.contains(&format!(".textContent = plot.{label};")));
        }
    }

    #[test]
    fn histogram_tick_labels_keep_a_valid_precision() {
        // `Math.round(0.1 / spacing)` asked `toFixed` for 1000 decimals when the
        // values span about 0.001, which throws before any bar is drawn.
        let histo = histogram("Value");
        assert!(!histo.contains("0.1 / xAxisTickSpacing"));
        assert!(histo.contains("Math.ceil(-Math.log10(xAxisTickSpacing) - 1e-9)"));
    }
}
