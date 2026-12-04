# Keeps Windows from sleeping while a long run is active. ASCII only. Stop by killing this process.
Add-Type -Namespace Win -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
# ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x1)
[Win.Power]::SetThreadExecutionState(2147483649) | Out-Null
while ($true) { Start-Sleep -Seconds 60 }
