import { app } from "/scripts/app.js";

// Dynamic binding utilities for Meshy nodes
// This file provides helper functions for creating dynamic node bindings

app.registerExtension({
    name: "Meshy.Binding",
    
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        // Add binding support for Meshy nodes
        if (nodeData.name.startsWith("Meshy")) {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            
            nodeType.prototype.onNodeCreated = function () {
                const result = onNodeCreated?.apply(this, arguments);
                
                // Setup bindings if defined
                for (const widget of this.widgets || []) {
                    if (widget.options?.["pysssss.binding"]) {
                        setupBinding(this, widget);
                    }
                }
                
                return result;
            };
        }
    }
});

function setupBinding(node, widget) {
    const bindings = widget.options["pysssss.binding"];
    
    for (const binding of bindings) {
        const sourceWidget = node.widgets.find(w => w.name === binding.source);
        if (!sourceWidget) continue;
        
        const originalCallback = sourceWidget.callback;
        sourceWidget.callback = function(value) {
            if (originalCallback) {
                originalCallback.call(this, value);
            }
            
            // Execute binding callbacks
            executeCallbacks(binding.callback, node, widget, sourceWidget);
        };
        
        // Initial execution
        executeCallbacks(binding.callback, node, widget, sourceWidget);
    }
}

function executeCallbacks(callbacks, node, targetWidget, sourceWidget) {
    for (const callback of callbacks) {
        if (callback.type === "if") {
            const conditionMet = evaluateCondition(callback.condition, sourceWidget);
            const actions = conditionMet ? callback.true : callback.false;
            
            for (const action of actions || []) {
                executeAction(action, targetWidget, sourceWidget);
            }
        }
    }
}

function evaluateCondition(conditions, sourceWidget) {
    for (const condition of conditions) {
        let left = condition.left;
        let right = condition.right;
        
        // Replace placeholders
        if (left === "$source.value") {
            left = JSON.stringify(sourceWidget.value);
        }
        
        // Evaluate operator
        switch (condition.op) {
            case "eq":
                if (left !== right) return false;
                break;
            case "neq":
                if (left === right) return false;
                break;
        }
    }
    return true;
}

function executeAction(action, targetWidget, sourceWidget) {
    if (action.type !== "set") return;
    
    let value = action.value;
    
    // Parse target
    const target = action.target;
    
    if (target === "$this.disabled") {
        targetWidget.disabled = value;
    } else if (target === "$this.value") {
        targetWidget.value = typeof value === "string" ? JSON.parse(value) : value;
    } else if (target === "$this.options.values") {
        if (targetWidget.options) {
            targetWidget.options.values = value;
        }
    }
}

