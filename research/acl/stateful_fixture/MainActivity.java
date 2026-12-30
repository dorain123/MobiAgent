package org.autosearch.oraclefixture;

import android.app.Activity;
import android.os.Bundle;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import org.json.JSONObject;

/** Regression fixture for observable controls; not an application-population sample. */
public class MainActivity extends Activity {
    @Override
    public void onCreate(Bundle saved) {
        super.onCreate(saved);
        String condition = getIntent().getStringExtra("condition");
        int variant = getIntent().getIntExtra("variant", 0);
        int hidden = "hidden_filter".equals(condition) ? 1 : 0;
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(24, 70, 24, 24);
        TextView title = new TextView(this);
        title.setText("Saved search");
        title.setTextSize(26);
        layout.addView(title);
        TextView home = new TextView(this);
        home.setText("Home");
        home.setSelected(true);
        layout.addView(home);
        EditText query = new EditText(this);
        query.setSingleLine(true);
        query.setText(("wrong_query".equals(condition) ? "tea" : "coffee") + variant);
        layout.addView(query);
        CheckBox unread = new CheckBox(this);
        unread.setText("Only unread");
        unread.setChecked("wrong_check".equals(condition));
        layout.addView(unread);
        TextView banner = new TextView(this);
        banner.setText("dynamic".equals(condition) ? "Updates: 9317" : "Updates: 2841");
        layout.addView(banner);
        Button confirm = new Button(this);
        confirm.setText("Open results");
        confirm.setOnClickListener(v -> confirm.setText(hidden == 0 ? "Standard results" : "Filtered results"));
        layout.addView(confirm);
        setContentView(layout);
        try {
            JSONObject truth = new JSONObject();
            truth.put("checked", unread.isChecked());
            truth.put("query", query.getText().toString());
            truth.put("filter", hidden);
            try (FileOutputStream stream = openFileOutput("oracle.json", MODE_PRIVATE)) {
                stream.write(truth.toString().getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception error) {
            throw new IllegalStateException("Could not publish control-state oracle", error);
        }
    }
}
