let chartInstance = null;

async function upload(type) {
  const fileInput = document.getElementById(type + 'File');
  const file = fileInput.files[0];

  if (!file) {
    alert("Please upload a file!");
    return;
  }

  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await fetch(`http://127.0.0.1:5000/predict/${type}`, {
      method: 'POST',
      body: formData
    });

    if (!response.ok) {
      throw new Error("Server error or invalid response");
    }

    const result = await response.json();

    // Display the results
    document.getElementById('result').innerHTML = `
      <h3>Results for ${type.toUpperCase()} Data</h3>
      <p><strong>Total Transactions:</strong> ${result.total}</p>
      <p><strong>Normal:</strong> ${result.normal}</p>
      <p><strong>Fraudulent:</strong> ${result.fraud}</p>
    `;

    // Draw or update the chart
    const ctx = document.getElementById('fraudChart').getContext('2d');

    if (chartInstance) {
      chartInstance.destroy(); // Destroy existing chart before drawing new one
    }

    chartInstance = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ['Total', 'Normal', 'Fraud'],
        datasets: [{
          label: 'Transaction Summary',
          data: [result.total, result.normal, result.fraud],
          backgroundColor: ['#007bff', '#28a745', '#dc3545'],
          borderColor: ['#007bff', '#28a745', '#dc3545'],
          borderWidth: 1
        }]
      },
      options: {
        responsive: true,
        scales: {
          y: {
            beginAtZero: true,
            ticks: {
              precision: 0
            }
          }
        }
      }
    });

  } catch (error) {
    console.error("Error:", error);
    alert("Failed to get prediction. Please try again or check server.");
  }
}
