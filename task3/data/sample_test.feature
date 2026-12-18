Feature: Mark Task as Completed
  As a user
  I want to mark tasks as completed
  So that I can track my progress and manage my to-do list effectively

  Scenario: Basic Flow - Mark Task as Completed
    Given I have added a task "Sample task" to my to-do list
    When I check the checkbox next to the task
    Then the task should be marked as completed
    And the task should be visually distinguished (e.g., strikethrough or faded text)
    And the 'items left' counter should decrease by one