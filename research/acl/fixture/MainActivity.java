package org.autosearch.oraclefixture;

import android.app.Activity;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import org.json.JSONObject;

/** A controlled observation-equivalence probe, not a real application benchmark. */
public class MainActivity extends Activity {
    private LinearLayout layout;

    private TextView text(String value, int id, int size) {
        TextView view = new TextView(this);
        view.setId(id);
        view.setText(value);
        view.setTextSize(size);
        view.setPadding(16, 12, 16, 12);
        layout.addView(view);
        return view;
    }

    @Override
    public void onCreate(Bundle saved) {
        super.onCreate(saved);
        String condition = getIntent().getStringExtra("condition");
        if (condition == null) condition = "exact";
        int variant = getIntent().getIntExtra("variant", 0);
        int tab = condition.equals("wrong_tab") ? 1 : 0;
        int quantity = 10 + variant + (condition.equals("wrong_quantity") ? 1 : 0);
        int hiddenFilter = condition.equals("hidden_filter") ? 1 : 0;
        String title = condition.equals("wrong_title") ? "Orders" : "Basket";
        boolean modal = condition.equals("modal");
        layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(12, 28, 12, 12);
        layout.setBackgroundColor(0xfffafafa);
        text(title, 0x7f010001, 26);
        text("Item " + (variant + 1), 0x7f010002, 20);
        text("Quantity: " + quantity, 0x7f010003, 20);
        text(condition.equals("dynamic") ? "Updates: 9317" : "Updates: 2841", 0x7f010004, 16);
        LinearLayout tabs = new LinearLayout(this);
        String[] names = {"Home", "Search", "Profile"};
        for (int i = 0; i < names.length; i++) {
            Button button = new Button(this);
            button.setId(0x7f010010 + i);
            button.setText(names[i]);
            button.setSelected(i == tab);
            tabs.addView(button, new LinearLayout.LayoutParams(0, 100, 1));
        }
        layout.addView(tabs);
        Button confirm = new Button(this);
        confirm.setText("Confirm item");
        // A hidden filter changes the next action's semantic outcome, while the UI stays identical.
        final int filterValue = hiddenFilter;
        confirm.setOnClickListener(v -> confirm.setText(filterValue == 0 ? "Standard receipt" : "Filtered receipt"));
        layout.addView(confirm);
        if (modal) text("Confirmation required", 0x7f010020, 22);
        setContentView(layout);
        try {
            JSONObject truth = new JSONObject();
            truth.put("tab", tab);
            truth.put("quantity", quantity);
            truth.put("filter", hiddenFilter);
            truth.put("title", title);
            truth.put("modal", modal);
            // The dynamic banner is intentionally outside the task-relevant state projection.
            try (FileOutputStream stream = openFileOutput("oracle.json", MODE_PRIVATE)) {
                stream.write(truth.toString().getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception error) {
            throw new IllegalStateException("Could not publish fixture oracle", error);
        }
    }
}
